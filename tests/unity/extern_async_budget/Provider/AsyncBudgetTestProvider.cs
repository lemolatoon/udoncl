using Udoncl.Runtime;

public sealed class AsyncBudgetTestProvider : UdonclAsyncBudgetProvider
{
    public int sliceCredits;
    public int deniedSlices;
    public int admittedSlices;
    public int endedSlices;
    public int readbacks;
    public int sliceMicroseconds;
    public int readbackMicroseconds;

    public override bool TryBeginSlice()
    {
        if (sliceCredits == 0)
        {
            deniedSlices++;
            return false;
        }
        sliceCredits--;
        admittedSlices++;
        return true;
    }

    public override void EndSlice(int elapsedMicroseconds)
    {
        endedSlices++;
        sliceMicroseconds += elapsedMicroseconds;
    }

    public override void ChargeReadback(int elapsedMicroseconds)
    {
        readbacks++;
        readbackMicroseconds += elapsedMicroseconds;
    }
}
