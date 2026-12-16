using System.IO.MemoryMappedFiles;

namespace GemmaCpu.Weights;

/// <summary>The weights file, mapped read-only; every weight is a slice of the view, never a copy.</summary>
internal sealed unsafe class MappedWeights : IDisposable
{
    private readonly MemoryMappedFile _file;
    private readonly MemoryMappedViewAccessor? _view;

    // The view is reachable only through a pointer; this class is the one place that holds it.
    private readonly byte* _base;
    private bool _disposed;

    public MappedWeights(string path)
    {
        Length = new FileInfo(path).Length;
        _file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        try
        {
            _view = _file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* mapped = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref mapped);
            _base = mapped + _view.PointerOffset;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public long Length { get; }

    /// <summary>length values of T at byte offset in the file.</summary>
    public ReadOnlySpan<T> Slice<T>(long offset, int length)
        where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (offset < 0 || length < 0 || offset > Length - (long)length * sizeof(T))
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"[{offset}, +{length} x {sizeof(T)}) is outside the {Length}-byte file");
        }

        return new ReadOnlySpan<T>(_base + offset, length);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        if (_base != null)
        {
            _view!.SafeMemoryMappedViewHandle.ReleasePointer();
        }

        _view?.Dispose();
        _file.Dispose();
    }
}
