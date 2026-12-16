fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-link-arg-bin=memfind-hook=/ENTRY:hook_start");
    // Debug builds can call the CRT for compiler-generated memcpy and memset.
    if std::env::var("PROFILE").as_deref() == Ok("release") {
        println!("cargo:rustc-link-arg-bin=memfind-hook=/NODEFAULTLIB");
    } else {
        println!("cargo:rustc-link-lib=vcruntime");
        println!("cargo:rustc-link-lib=ucrt");
    }
}
