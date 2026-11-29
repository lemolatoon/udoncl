using Lemolatoon.Udoncl.Generated;
using UdonSharp;
using UnityEngine;
using VRC.SDK3.Components;
using VRC.SDK3.UdonNetworkCalling;
using VRC.SDKBase;
using VRC.Udon.Common.Interfaces;

[UdonBehaviourSyncMode(BehaviourSyncMode.Manual)]
public class WaterOilExhibit : UdonSharpBehaviour
{
    [SerializeField]
    private UdonclWaterOilMdBinding binding;

    [SerializeField]
    private VRCPickup pickup;

    [SerializeField]
    private VRCObjectSync objectSync;

    [SerializeField]
    private Rigidbody body;

    [SerializeField]
    private Transform dock;

    [SerializeField]
    private Transform movingDisplay;

    [SerializeField]
    private Renderer liquidRenderer;

    [SerializeField]
    private Material liquidMaterial;

    private const int Docked = 0;
    private const int Held = 1;
    private const int Returning = 2;
    private const int Seed = 7748;
    private const float PairSeconds = 2f / 180f;
    private const float FieldPeriod = 1f / 15f;
    private const float MixPeriod = 0.45f;
    private const float InputPeriod = 0.18f;
    private const int InputTimeoutMs = 600;
    private const int DesktopDurationMs = 2000;
    private const float Gravity = 3.924f;
    private const float FilterTime = 0.026f;

    [UdonSynced]
    private int syncOwner = -1;

    [UdonSynced]
    private int syncMode;

    [UdonSynced]
    private int syncGeneration;

    [UdonSynced]
    private bool syncHasMixing;

    [UdonSynced]
    private int syncMixing;

    [UdonSynced]
    private Vector3 syncGravity;

    [UdonSynced]
    private Vector3 syncLinear;

    [UdonSynced]
    private Vector3 syncOmega;

    [UdonSynced]
    private Vector3 syncAlpha;

    [UdonSynced]
    private int syncInputTime;

    [UdonSynced]
    private bool syncDesktop;

    [UdonSynced]
    private int syncDesktopTime;

    private bool initialized;
    private bool busy;
    private bool failed;
    private bool summaryQueued;
    private bool measuringField;
    private int appliedGeneration = -1;
    private int commandGeneration;
    private float timeDebt;
    private float nextField;
    private float nextMix;
    private float nextInput;
    private float nextReset;
    private float[] summary = new float[4];

    private Vector3 homeDisplayPosition;
    private Quaternion homeDisplayRotation;
    private Vector3 returnStartPosition;
    private Quaternion returnStartRotation;
    private float returnStarted;
    private int poseSamples;
    private Vector3 lastPosition;
    private Quaternion lastRotation;
    private Vector3 filteredVelocity;
    private Vector3 filteredSpin;
    private Vector3 filteredAcceleration;
    private Vector3 filteredAngularAcceleration;
    private Vector3 gravity;
    private Vector3 linear;
    private Vector3 omega;
    private Vector3 alpha;

    private void Start()
    {
        homeDisplayPosition = movingDisplay.localPosition;
        homeDisplayRotation = movingDisplay.localRotation;
        liquidRenderer.enabled = false;
        SendCustomEventDelayedFrames(nameof(_ResolveOwnership), 2);
    }

    public override void OnPickup()
    {
        VRCPlayerApi player = Networking.LocalPlayer;
        if (!Utilities.IsValid(player))
            return;
        if (!Networking.IsOwner(gameObject))
            Networking.SetOwner(player, gameObject);
        if (Networking.IsOwner(gameObject))
            BeginHold();
    }

    public override void OnPickupUseDown()
    {
        VRCPlayerApi player = Networking.LocalPlayer;
        if (!Utilities.IsValid(player) || player.IsUserInVR() || !LocalHolder())
            return;
        if (!Networking.IsOwner(gameObject) || syncMode != Held || syncDesktop)
            return;
        syncDesktopTime = Networking.GetServerTimeInMilliseconds();
        syncDesktop = true;
        PublishInput();
    }

    public override void OnDrop()
    {
        if (HasAuthority() && syncMode == Held)
            BeginReturn();
    }

    public override void OnOwnershipTransferred(VRCPlayerApi player)
    {
        ClearMotion();
        SendCustomEventDelayedFrames(nameof(_ResolveOwnership), 2);
    }

    public override void OnPlayerLeft(VRCPlayerApi player)
    {
        if (player.playerId == syncOwner)
        {
            ClearMotion();
            SendCustomEventDelayedFrames(nameof(_ResolveOwnership), 2);
        }
    }

    public void _ResolveOwnership()
    {
        if (!Networking.IsOwner(gameObject) || !Utilities.IsValid(Networking.LocalPlayer))
            return;
        if (!Networking.IsNetworkSettled)
        {
            SendCustomEventDelayedFrames(nameof(_ResolveOwnership), 2);
            return;
        }
        if (LocalHolder())
        {
            BeginHold();
            return;
        }

        int id = Networking.LocalPlayer.playerId;
        bool needsReturn = syncMode != Docked || !AtDock();
        if (syncOwner == id && syncMode == Returning)
            return;
        syncOwner = id;
        if (needsReturn)
        {
            if (!syncHasMixing)
                ResetState();
            BeginReturn();
        }
        else
        {
            syncMode = Docked;
            objectSync.SetKinematic(true);
            objectSync.SetGravity(false);
            PublishInput();
        }
    }

    [NetworkCallable(maxEventsPerSecond: 2)]
    public void ResetDocked()
    {
        if (!HasAuthority() || syncMode != Docked || pickup.IsHeld || !AtDock())
            return;
        if (Time.time < nextReset)
            return;
        nextReset = Time.time + 0.65f;
        ResetState();
        PublishInput();
    }

    private void ResetState()
    {
        syncGeneration++;
        syncHasMixing = true;
        syncMixing = 0;
        syncDesktop = false;
        ClearMotion();
    }

    private bool LocalHolder()
    {
        VRCPlayerApi player = pickup.currentPlayer;
        return pickup.IsHeld && Utilities.IsValid(player) && player.isLocal;
    }

    private bool AtDock()
    {
        return (body.position - dock.position).sqrMagnitude < 0.0004f
            && Quaternion.Angle(body.rotation, dock.rotation) < 4f;
    }

    private void BeginHold()
    {
        if (syncMode == Held && syncOwner == Networking.LocalPlayer.playerId)
            return;
        syncOwner = Networking.LocalPlayer.playerId;
        syncMode = Held;
        syncDesktop = false;
        ClearMotion();
        PublishInput();
    }

    private void BeginReturn()
    {
        syncMode = Returning;
        syncDesktop = false;
        returnStartPosition = body.position;
        returnStartRotation = body.rotation;
        returnStarted = Time.time;
        objectSync.SetKinematic(true);
        objectSync.SetGravity(false);
        ClearMotion();
        PublishInput();
    }

    private void UpdateReturn()
    {
        float progress = Mathf.Clamp01((Time.time - returnStarted) / 0.72f);
        float blend = progress * progress * (3f - 2f * progress);
        body.position = Vector3.Lerp(returnStartPosition, dock.position, blend);
        body.rotation = Quaternion.Slerp(returnStartRotation, dock.rotation, blend);
        if (progress >= 1f)
        {
            syncMode = Docked;
            PublishInput();
        }
    }

    private void ClearMotion()
    {
        poseSamples = 0;
        filteredVelocity = Vector3.zero;
        filteredSpin = Vector3.zero;
        filteredAcceleration = Vector3.zero;
        filteredAngularAcceleration = Vector3.zero;
        linear = Vector3.zero;
        omega = Vector3.zero;
        alpha = Vector3.zero;
    }

    private void PublishInput()
    {
        syncGravity = LocalGravity();
        syncLinear = syncMode == Held ? linear : Vector3.zero;
        syncOmega = syncMode == Held ? omega : Vector3.zero;
        syncAlpha = syncMode == Held ? alpha : Vector3.zero;
        syncInputTime = Networking.GetServerTimeInMilliseconds();
        nextInput = Time.time + InputPeriod;
        RequestSerialization();
    }

    private void UpdateDesktop(bool authority, int serverTime)
    {
        int age = serverTime - syncDesktopTime;
        if (
            syncDesktop
            && syncMode == Held
            && age >= 0
            && age < DesktopDurationMs
            && (authority || FreshOwnerInput(serverTime))
        )
        {
            float time = age * 0.001f;
            float envelope = Mathf.Sin(time * Mathf.PI * 0.5f);
            envelope *= envelope;
            movingDisplay.localPosition =
                homeDisplayPosition
                + envelope
                    * new Vector3(
                        0.2482f * Mathf.Sin(time * Mathf.PI * 4.2f),
                        0.146f * Mathf.Sin(time * Mathf.PI * 3.8f + 0.75f),
                        0.073f * Mathf.Sin(time * Mathf.PI * 5.2f)
                    );
            float roll =
                2.55f * Mathf.Rad2Deg * envelope * Mathf.Sin(time * Mathf.PI * 4.88f + 2.70f);
            movingDisplay.localRotation =
                homeDisplayRotation * Quaternion.AngleAxis(roll, Vector3.forward);
            return;
        }
        movingDisplay.localPosition = homeDisplayPosition;
        movingDisplay.localRotation = homeDisplayRotation;
        if (authority && syncDesktop && age >= DesktopDurationMs)
        {
            syncDesktop = false;
            PublishInput();
        }
    }

    private bool Finite(float value)
    {
        return value >= -1000000f && value <= 1000000f;
    }

    private bool FiniteVector(Vector3 value)
    {
        return Finite(value.x) && Finite(value.y) && Finite(value.z);
    }

    private Vector3 LocalGravity()
    {
        Vector3 projected = Quaternion.Inverse(movingDisplay.rotation) * Vector3.down;
        if (!FiniteVector(projected))
            return Vector3.down * Gravity;
        return projected.normalized * Gravity;
    }

    private void SampleOwnerMotion(float dt)
    {
        Vector3 position = movingDisplay.position;
        Quaternion rotation = movingDisplay.rotation;
        if (
            !(dt >= 0.002f && dt <= 0.09f)
            || !FiniteVector(position)
            || !Finite(rotation.x)
            || !Finite(rotation.y)
            || !Finite(rotation.z)
            || !Finite(rotation.w)
        )
        {
            ClearMotion();
            return;
        }
        if (poseSamples == 0)
        {
            poseSamples = 1;
            lastPosition = position;
            lastRotation = rotation;
            return;
        }
        Quaternion difference = rotation * Quaternion.Inverse(lastRotation);
        if (difference.w < 0f)
            difference = new Quaternion(-difference.x, -difference.y, -difference.z, -difference.w);
        difference.ToAngleAxis(out float angle, out Vector3 axis);
        if (
            !Finite(angle)
            || !FiniteVector(axis)
            || (position - lastPosition).sqrMagnitude > 0.36f
            || angle > 110f
        )
            ClearMotion();

        if (poseSamples != 0)
        {
            float blend = dt / (dt + FilterTime);
            Vector3 velocity = Vector3.ClampMagnitude((position - lastPosition) / dt, 14f);
            Vector3 spin = Vector3.ClampMagnitude(axis * (angle * Mathf.Deg2Rad / dt), 90f);
            Vector3 oldVelocity = filteredVelocity;
            Vector3 oldSpin = filteredSpin;
            filteredVelocity = Vector3.Lerp(filteredVelocity, velocity, blend);
            filteredSpin = Vector3.Lerp(filteredSpin, spin, blend);
            if (poseSamples > 1)
            {
                filteredAcceleration = Vector3.Lerp(
                    filteredAcceleration,
                    (filteredVelocity - oldVelocity) / dt,
                    blend
                );
                filteredAngularAcceleration = Vector3.Lerp(
                    filteredAngularAcceleration,
                    (filteredSpin - oldSpin) / dt,
                    blend
                );
                Quaternion inverse = Quaternion.Inverse(rotation);
                linear = Vector3.ClampMagnitude(inverse * (-0.4f * filteredAcceleration), 130f);
                omega = Vector3.ClampMagnitude(inverse * (0.1f * filteredSpin), 11f);
                alpha = Vector3.ClampMagnitude(
                    inverse * (0.01f * filteredAngularAcceleration),
                    60f
                );
            }
        }
        poseSamples = Mathf.Min(2, poseSamples + 1);
        lastPosition = position;
        lastRotation = rotation;
    }

    private bool FreshOwnerInput(int serverTime)
    {
        VRCPlayerApi poseOwner = Networking.GetOwner(gameObject);
        int age = serverTime - syncInputTime;
        return Utilities.IsValid(poseOwner)
            && poseOwner.playerId == syncOwner
            && syncMode == Held
            && age >= 0
            && age <= InputTimeoutMs
            && FiniteVector(syncGravity)
            && FiniteVector(syncLinear)
            && FiniteVector(syncOmega)
            && FiniteVector(syncAlpha);
    }

    private bool HasAuthority()
    {
        VRCPlayerApi player = Networking.LocalPlayer;
        return Utilities.IsValid(player)
            && Networking.IsOwner(gameObject)
            && player.playerId == syncOwner;
    }

    private void LateUpdate()
    {
        bool owner = HasAuthority();
        int now = Networking.GetServerTimeInMilliseconds();
        if (owner && syncMode == Returning)
            UpdateReturn();
        UpdateDesktop(owner, now);

        gravity = LocalGravity();
        if (owner && syncMode == Held && LocalHolder())
        {
            SampleOwnerMotion(Time.deltaTime);
            if (Time.time >= nextInput)
                PublishInput();
        }
        else if (!owner && FreshOwnerInput(now))
        {
            gravity = Vector3.ClampMagnitude(syncGravity, Gravity);
            linear = Vector3.ClampMagnitude(syncLinear, 130f);
            omega = Vector3.ClampMagnitude(syncOmega, 11f);
            alpha = Vector3.ClampMagnitude(syncAlpha, 60f);
        }
        else
            ClearMotion();

        if (!failed && Networking.IsNetworkSettled)
            Pump(owner);
    }

    private void Pump(bool owner)
    {
        timeDebt = Mathf.Min(timeDebt + Time.deltaTime, 2.5f * PairSeconds);
        if (busy)
            return;

        int status;
        if (!initialized || appliedGeneration != syncGeneration)
        {
            liquidRenderer.enabled = false;
            summaryQueued = false;
            commandGeneration = syncGeneration;
            busy = true;
            if (initialized)
                status = binding.StartReset(Seed, 0, this, nameof(_OnReset));
            else
                status = binding.StartInitialize(
                    Seed,
                    syncHasMixing ? Mathf.Clamp(syncMixing, 0, 1000) : 0,
                    this,
                    nameof(_OnInitialized)
                );
            Started(status);
            return;
        }
        if (summaryQueued)
        {
            summaryQueued = false;
            if (owner)
            {
                commandGeneration = appliedGeneration;
                busy = true;
                Started(binding.StartReadMixingSummary(summary, this, nameof(_OnMixing)));
                return;
            }
        }
        if (Time.time >= nextField)
        {
            nextField = Time.time + FieldPeriod;
            measuringField = owner && Time.time >= nextMix;
            if (measuringField)
                nextMix = Time.time + MixPeriod;
            commandGeneration = appliedGeneration;
            busy = true;
            Started(binding.StartRefreshField(measuringField ? 1 : 0, this, nameof(_OnField)));
            return;
        }

        int pairs = Mathf.Min(2, Mathf.FloorToInt(timeDebt / PairSeconds));
        if (pairs == 0)
            return;
        status = binding.TrySetMotion(
            Mathf.Clamp(gravity.x, -Gravity, Gravity),
            Mathf.Clamp(gravity.y, -Gravity, Gravity),
            Mathf.Clamp(gravity.z, -Gravity, Gravity),
            linear.x,
            linear.y,
            linear.z,
            omega.x,
            omega.y,
            omega.z,
            alpha.x,
            alpha.y,
            alpha.z,
            out int result
        );
        if (!Check("motion", status, result))
            return;
        busy = true;
        timeDebt -= pairs * PairSeconds;
        Started(binding.StartStepPairs(pairs, this, nameof(_OnStep)));
    }

    private void Started(int status)
    {
        if (status != 0)
        {
            busy = false;
            Check("launch", status, 0);
        }
    }

    private bool Check(string operation, int status, int result)
    {
        if (status == 0 && result == 0)
            return true;
        failed = true;
        liquidRenderer.enabled = false;
        Debug.LogError($"Water and oil {operation} failed ({status}, {result}).");
        return false;
    }

    public void _OnInitialized()
    {
        busy = false;
        int status = binding.TryGetInitializeResult(out int result);
        if (!Check("initialize", status, result))
            return;
        initialized = true;
        appliedGeneration = commandGeneration;
        nextField = 0f;
        liquidMaterial.SetTexture("_DensityField", binding.GetDensityFieldTexture());
    }

    public void _OnReset()
    {
        busy = false;
        int status = binding.TryGetResetResult(out int result);
        if (!Check("reset", status, result))
            return;
        appliedGeneration = commandGeneration;
        nextField = 0f;
    }

    public void _OnStep()
    {
        busy = false;
        int status = binding.TryGetStepPairsResult(out int result);
        Check("step", status, result);
    }

    public void _OnField()
    {
        busy = false;
        int status = binding.TryGetRefreshFieldResult(out int result);
        if (!Check("field", status, result) || commandGeneration != syncGeneration)
            return;
        liquidRenderer.enabled = true;
        summaryQueued = measuringField;
    }

    public void _OnMixing()
    {
        busy = false;
        int status = binding.GetLastReadbackStatus();
        if (
            status != 0
            || !HasAuthority()
            || commandGeneration != syncGeneration
            || !(summary[0] >= 0f && summary[0] <= 1f)
            || !Finite(summary[1])
        )
            return;
        syncMixing = Mathf.RoundToInt(1000f * Mathf.Clamp01((summary[0] - 0.09f) / 0.55f));
        syncHasMixing = true;
        PublishInput();
    }
}
