using Lemolatoon.Udoncl.Generated;
using UdonSharp;

public sealed class AsyncBudgetTestDriver : UdonSharpBehaviour
{
    public UdonclArtifactCheckpointModelsBinding first;
    public UdonclArtifactCheckpointModelsBinding second;
    public int firstInitializeStatus;
    public int secondInitializeStatus;
    public int firstInitializeResult;
    public int secondInitializeResult;
    public bool missingProviderReported;
    public int firstStartStatus;
    public int secondStartStatus;
    public bool bothInitiallyBusy;
    public bool firstCompleted;
    public bool secondCompleted;
    public int firstCompletionStatus;
    public int secondCompletionStatus;
    public int firstResult;
    public int secondResult;
    public int readbackStartStatus;
    public int readbackStatus;
    public bool readbackCompleted;
    public float[] firstOutput = new float[8];

    public void InitializeBindings()
    {
        firstInitializeStatus = first.TryInitialize(out firstInitializeResult);
        secondInitializeStatus = second.TryInitialize(out secondInitializeResult);
    }

    public void BeginWithoutProvider()
    {
        missingProviderReported =
            first.StartRunFirst(this, nameof(FirstCompleted))
                == UdonclArtifactCheckpointModelsBinding.StatusNotInitialized
            && first.GetLastAsyncDiagnostic()
                == UdonclArtifactCheckpointModelsBinding.AsyncDiagnosticMissingBudgetProvider;
    }

    public void BeginBoth()
    {
        firstStartStatus = first.StartRunFirst(this, nameof(FirstCompleted));
        secondStartStatus = second.StartRunSecond(this, nameof(SecondCompleted));
        bothInitiallyBusy =
            first.GetRunFirstStatus() == UdonclArtifactCheckpointModelsBinding.StatusBusy
            && second.GetRunSecondStatus() == UdonclArtifactCheckpointModelsBinding.StatusBusy;
    }

    public void FirstCompleted()
    {
        firstCompletionStatus = first.TryGetRunFirstResult(out firstResult);
        firstCompleted = true;
    }

    public void SecondCompleted()
    {
        secondCompletionStatus = second.TryGetRunSecondResult(out secondResult);
        secondCompleted = true;
    }

    public void BeginReadback()
    {
        readbackStartStatus = first.StartReadFirstOutput(
            firstOutput,
            this,
            nameof(ReadbackCompleted)
        );
    }

    public void ReadbackCompleted()
    {
        readbackStatus = first.GetLastReadbackStatus();
        readbackCompleted = true;
    }
}
