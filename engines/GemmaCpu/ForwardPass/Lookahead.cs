using GemmaCpu.MatMul;
using GemmaCpu.Threads;

namespace GemmaCpu.ForwardPass;

/// <summary>
///     Pulls this worker's share of the next region's weights into L2 a few rows at a time, spread over the
///     current region's kernel calls, so the DRAM stream overlaps compute instead of stalling the first tile.
/// </summary>
internal ref struct Lookahead
{
    private Projection[] _projections;
    private ReadOnlySpan<sbyte> _weights;
    private int _count;
    private int _index;
    private int _row;
    private int _worker;
    private int _threads;
    private int _from;
    private int _to;
    public int Rows;

    public void Init(Projection[] projections, int count, int worker, int threads)
    {
        _projections = projections;
        _count = count;
        _worker = worker;
        _threads = threads;
        Rows = 0;
        for (var i = 0; i < _count; i++)
        {
            var regionProjections = projections.AsSpan(0, count);
            var (from, to) = Share(regionProjections, i, worker, threads);
            Rows += from < to ? projections[i].Weight.Rows : 0;
        }

        _index = -1;
        NextProjection();
    }

    private void NextProjection()
    {
        while (++_index < _count)
        {
            var regionProjections = _projections.AsSpan(0, _count);
            var (from, to) = Share(regionProjections, _index, _worker, _threads);
            if (from < to)
            {
                _weights = _projections[_index].Weight.Data;
                _from = from * 16;
                _to = to * 16;
                _row = 0;
                return;
            }
        }
    }

    /// <summary>Prefetch the next rows rows of the share.</summary>
    public void Step(int rows)
    {
        for (; rows > 0 && _index < _count; rows--)
        {
            var columns = _projections[_index].Weight.Columns;
            var rowShare = _weights.Slice(_row * columns + _from, _to - _from);
            Prefetch.ToL2(rowShare);
            if (++_row == _projections[_index].Weight.Rows)
            {
                NextProjection();
            }
        }
    }

    /// <summary>The column blocks of projections[index] that worker computes, when the blocks of all projections are split as one list.</summary>
    public static (int From, int To) Share(ReadOnlySpan<Projection> projections, int index, int worker, int threads)
    {
        int total = 0;
        int first = 0;
        for (var p = 0; p < projections.Length; p++)
        {
            total += projections[p].Blocks;
            first += p < index ? projections[p].Blocks : 0;
        }

        var (from, to) = Workers.Split(total, worker, threads);
        var start = Math.Max(from, first) - first;
        var end = Math.Min(to, first + projections[index].Blocks) - first;
        return (start, end);
    }
}
