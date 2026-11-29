using UdonSharp;
using UnityEngine;
using VRC.Udon.Common.Interfaces;

[UdonBehaviourSyncMode(BehaviourSyncMode.None)]
public class WaterOilReset : UdonSharpBehaviour
{
    [SerializeField]
    private WaterOilExhibit exhibit;

    public override void Interact()
    {
        exhibit.SendCustomNetworkEvent(
            NetworkEventTarget.Owner,
            nameof(WaterOilExhibit.ResetDocked)
        );
    }
}
