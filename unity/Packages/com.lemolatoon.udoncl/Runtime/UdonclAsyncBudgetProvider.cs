using UdonSharp;

namespace Udoncl.Runtime
{
    /// <summary>
    /// Supplies a world's budget policy for asynchronous UdonCL bindings.
    /// </summary>
    public abstract class UdonclAsyncBudgetProvider : UdonSharpBehaviour
    {
        /// <summary>Returns whether the binding may start another execution slice.</summary>
        public abstract bool TryBeginSlice();

        /// <summary>Records the elapsed execution time of an admitted slice.</summary>
        public abstract void EndSlice(int elapsedMicroseconds);

        /// <summary>Records the elapsed processing time of an asynchronous readback.</summary>
        public abstract void ChargeReadback(int elapsedMicroseconds);

        /// <summary>Records estimated Device work submitted by the binding.</summary>
        public virtual void ChargeDeviceWork(long estimatedUnits) { }
    }
}
