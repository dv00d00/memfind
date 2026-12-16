//! Windows x64 prompt relay. The CLI owns discovery, hook settings and cold starts.
#![no_std]
#![no_main]
#![windows_subsystem = "windows"]

use core::ptr::{null, null_mut};
use windows_sys::{
    Win32::{
        Foundation::*,
        Security::{
            Authorization::{GetSecurityInfo, SE_KERNEL_OBJECT},
            *,
        },
        Storage::FileSystem::*,
        System::{
            Console::*, Environment::GetEnvironmentVariableW, LibraryLoader::GetModuleFileNameW,
            SystemInformation::GetTickCount64, Threading::*,
        },
    },
    core::w,
};

// The process serves one request. Exit also releases handles on errors and timeouts.
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { ExitProcess(0) }
}

unsafe extern "system" fn expired(_: *mut core::ffi::c_void, _: bool) {
    unsafe { ExitProcess(0) }
}

fn deadline(ms: u32) -> Option<()> {
    if ms == 0 {
        return None;
    }
    let mut timer = null_mut();
    // The callback owns no data. All deadlines expire with the process.
    let ok = unsafe {
        CreateTimerQueueTimer(
            &mut timer,
            null_mut(),
            Some(expired),
            null(),
            ms,
            0,
            WT_EXECUTEONLYONCE,
        )
    };
    (ok != 0).then_some(())
}

fn read(h: HANDLE, dst: &mut [u8]) -> Option<usize> {
    let mut n = 0;
    let ok = unsafe { ReadFile(h, dst.as_mut_ptr(), dst.len() as u32, &mut n, null_mut()) };
    if ok == 0 && unsafe { GetLastError() } != ERROR_BROKEN_PIPE {
        return None;
    }
    Some(n as usize)
}

fn read_to_end(h: HANDLE, dst: &mut [u8]) -> Option<usize> {
    let mut used = 0;
    while used < dst.len() {
        let n = read(h, &mut dst[used..])?;
        if n == 0 {
            return Some(used);
        }
        used += n;
    }
    None
}

fn exactly(h: HANDLE, mut dst: &mut [u8]) -> Option<()> {
    while !dst.is_empty() {
        let n = read(h, dst)?;
        if n == 0 {
            return None;
        }
        dst = &mut dst[n..];
    }
    Some(())
}

fn write(h: HANDLE, src: &[u8]) -> Option<()> {
    if src.is_empty() {
        return Some(());
    }
    let mut n = 0;
    let ok = unsafe { WriteFile(h, src.as_ptr(), src.len() as u32, &mut n, null_mut()) };
    (ok != 0 && n as usize == src.len()).then_some(())
}

// Match NamedPipeClientStream's CurrentUserOnly before sending any prompt.
fn own_pipe(pipe: HANDLE) -> bool {
    let mut owner = null_mut();
    let mut sd = null_mut();
    let mut token = null_mut();
    let mut info = [0usize; 32];
    let mut len = 0;
    // The security descriptor holds owner. The aligned buffer holds TOKEN_USER and its SID.
    unsafe {
        GetSecurityInfo(
            pipe,
            SE_KERNEL_OBJECT,
            OWNER_SECURITY_INFORMATION,
            &mut owner,
            null_mut(),
            null_mut(),
            null_mut(),
            &mut sd,
        ) == ERROR_SUCCESS
            && !owner.is_null()
            && OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) != 0
            && GetTokenInformation(
                token,
                TokenUser,
                info.as_mut_ptr().cast(),
                size_of_val(&info) as u32,
                &mut len,
            ) != 0
            && EqualSid(owner, (*info.as_ptr().cast::<TOKEN_USER>()).User.Sid) != 0
    }
}

fn sibling(path: &mut [u16], name: &[u8]) -> Option<()> {
    let n =
        unsafe { GetModuleFileNameW(null_mut(), path.as_mut_ptr(), path.len() as u32) } as usize;
    if n >= path.len() {
        return None;
    }
    let start = path[..n].iter().rposition(|&c| c == b'\\' as u16)? + 1;
    for (slot, &c) in path
        .get_mut(start..start + name.len())?
        .iter_mut()
        .zip(name)
    {
        *slot = c as u16;
    }
    Some(())
}

// Hand off the original, unread stdin to the sibling CLI. Never resolve an executable via PATH.
#[cold]
fn cold(path: &mut [u16], command: &mut [u16], budget: u32) -> Option<()> {
    sibling(path, b"memfind.exe\0")?;
    unsafe {
        let startup = STARTUPINFOW {
            cb: size_of::<STARTUPINFOW>() as u32,
            dwFlags: STARTF_USESTDHANDLES,
            hStdInput: GetStdHandle(STD_INPUT_HANDLE),
            hStdOutput: GetStdHandle(STD_OUTPUT_HANDLE),
            hStdError: GetStdHandle(STD_ERROR_HANDLE),
            ..Default::default()
        };
        for handle in [startup.hStdInput, startup.hStdOutput, startup.hStdError] {
            SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        }
        let mut child = PROCESS_INFORMATION::default();
        if CreateProcessW(
            path.as_ptr(),
            command.as_mut_ptr(),
            null(),
            null(),
            1,
            CREATE_NO_WINDOW,
            null(),
            null(),
            &startup,
            &mut child,
        ) != 0
            && WaitForSingleObject(child.hProcess, budget) == WAIT_TIMEOUT
        {
            TerminateProcess(child.hProcess, 0);
        }
    }
    Some(())
}

const MAX_FRAME: usize = 16 * 1024 * 1024;
const OPTIONS: usize = 29; // QueryHost.WriteOptions: two i32, bool, f32, two f64.
const HEADER: usize = 8 + OPTIONS + 1;
const PIPE_PREFIX: &str = r"\\.\pipe\memfind-";

// QueryHost.Context uses a BinaryWriter string. Leave room for four length bytes
// ahead of stdin so that even a long event never needs moving.
fn request<'a>(buf: &'a mut [u8], len: usize, options: &[u8], ms: u32) -> Option<&'a [u8]> {
    let width = (usize::BITS - len.leading_zeros()).div_ceil(7) as usize;
    let start = 4 - width;
    let mut n = len;
    for byte in &mut buf[start + 8..12] {
        *byte = (n & 127) as u8 | if n >= 128 { 128 } else { 0 };
        n >>= 7;
    }
    let size = width + len + OPTIONS + 4;
    if size > MAX_FRAME || len == 0 || ms == 0 {
        return None;
    }
    let mut pos = start;
    for byte in (-1i32)
        .to_le_bytes()
        .into_iter()
        .chain((size as u32).to_le_bytes())
    {
        buf[pos] = byte;
        pos += 1;
    }
    pos = 12 + len;
    for byte in options.iter().copied().chain(ms.to_le_bytes()) {
        buf[pos] = byte;
        pos += 1;
    }
    Some(&buf[start..pos])
}

fn run(path: &mut [u16], config: &mut [u16], buf: &mut [u8]) -> Option<()> {
    let start = unsafe { GetTickCount64() };
    sibling(path, b"memfind-hook.bin\0")?;
    let file = unsafe {
        CreateFileW(
            path.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_DELETE,
            null(),
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            null_mut(),
        )
    };
    if file == INVALID_HANDLE_VALUE {
        return None;
    }
    // QueryHost.ConfigureHook writes MFH1, budget, options, CLI-only flag, then two UTF-16Z strings.
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(config.as_mut_ptr().cast::<u8>(), size_of_val(config))
    };
    let count = read_to_end(file, bytes)?;
    if count < HEADER + 4 || count % 2 != 0 || &bytes[..4] != b"MFH1" {
        return None;
    }
    let budget = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let cli_only = bytes[HEADER - 1] != 0;
    let (header, strings) = config[..count / 2].split_at_mut(HEADER / 2);
    let options =
        unsafe { core::slice::from_raw_parts(header.as_ptr().cast::<u8>().add(8), OPTIONS) };
    let end = strings.iter().position(|&c| c == 0)?;
    let (pipe_name, command) = strings.split_at_mut(end + 1);
    if !pipe_name
        .iter()
        .copied()
        .take(PIPE_PREFIX.len())
        .eq(PIPE_PREFIX.encode_utf16())
        || command.last() != Some(&0)
        || command.len() < 2
        || budget == 0
    {
        return None;
    }
    let remaining = || budget.saturating_sub((unsafe { GetTickCount64() } - start) as u32);
    let mut host = [0u16; 4];
    let disabled =
        unsafe { GetEnvironmentVariableW(w!("MEMFIND_HOOK_HOST"), host.as_mut_ptr(), 4) } == 3
            && host == [b'o' as u16, b'f' as u16, b'f' as u16, 0];
    let pipe = if cli_only || disabled {
        INVALID_HANDLE_VALUE
    } else {
        unsafe {
            CreateFileW(
                pipe_name.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                null(),
                OPEN_EXISTING,
                SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
                null_mut(),
            )
        }
    };
    if pipe == INVALID_HANDLE_VALUE || !own_pipe(pipe) {
        return cold(path, command, remaining());
    }

    deadline(remaining())?;
    let len = read_to_end(
        unsafe { GetStdHandle(STD_INPUT_HANDLE) },
        &mut buf[12..12 + MAX_FRAME],
    )?;
    // StreamReader in the CLI consumes an optional UTF-8 BOM.
    let skip = if matches!(&buf[12..12 + len], [0xef, 0xbb, 0xbf, ..]) {
        3
    } else {
        0
    };
    let message = request(&mut buf[skip..], len - skip, options, remaining())?;
    deadline(1000)?;
    write(pipe, message)?;
    let mut length = [0; 4];
    exactly(pipe, &mut length)?;
    // The host caps additional context at 3,000 characters, even when escaped.
    let reply = buf[..65536].get_mut(..u32::from_le_bytes(length) as usize)?;
    exactly(pipe, reply)?;
    write(unsafe { GetStdHandle(STD_OUTPUT_HANDLE) }, reply)
}

#[unsafe(no_mangle)]
pub extern "system" fn hook_start() -> ! {
    static mut PATH: [u16; 32768] = [0; 32768];
    static mut CONFIG: [u16; 32769] = [0; 32769];
    static mut BUFFER: [u8; MAX_FRAME + 12] = [0; MAX_FRAME + 12];
    // Only the entry thread accesses these buffers. Timer callbacks just exit.
    unsafe {
        let path = &raw mut PATH;
        let config = &raw mut CONFIG;
        let buffer = &raw mut BUFFER;
        let _ = run(&mut *path, &mut *config, &mut *buffer);
        ExitProcess(0)
    }
}
