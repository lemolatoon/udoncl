using Lemolatoon.Udoncl.Generated;
using TMPro;
using UdonSharp;
using UnityEngine;
using VRC.SDK3.UdonNetworkCalling;
using VRC.SDKBase;
using VRC.Udon.Common;
using VRC.Udon.Common.Interfaces;

[UdonBehaviourSyncMode(BehaviourSyncMode.Manual)]
public class CartPoleExhibit : UdonSharpBehaviour
{
    [SerializeField]
    private UdonclCartpoleBinding binding;

    [SerializeField]
    private Transform railOrigin;

    [SerializeField]
    private Transform cartRoot;

    [SerializeField]
    private Transform polePivot;

    [SerializeField]
    private TMP_Text statusLabel;

    [SerializeField]
    private float railMetersPerUnit = 0.35f;

    [SerializeField]
    private float visiblePoleLength = 0.7f;

    [SerializeField]
    private bool logPolicyDiagnostics;

    private const float StepSeconds = 0.02f;
    private const float PositionLimit = 2.4f;
    private const float AngleLimit = 12f * Mathf.Deg2Rad;
    private const float ForceMagnitude = 10f;
    private const float Gravity = 9.8f;
    private const float CartMass = 1f;
    private const float PoleMass = 0.1f;
    private const float HalfPoleLength = 0.5f;
    private const float TotalMass = CartMass + PoleMass;
    private const float PoleMassLength = PoleMass * HalfPoleLength;

    private const float SnapshotSeconds = 0.1f;
    private const float RestartSeconds = 2f;
    private const float FallAnimationMilliseconds = 450f;
    private const int MaxStepsPerFrame = 4;
    private const int ObservationPreviewSteps = 2;
    private const int EvaluatedPolicyAgeInTicks = 3;
    private const float ArmContactRadius = 0.1f;
    private const float ArmReleaseRadius = 0.14f;
    private const float HandKickScale = 0.65f;
    private const float MinimumHandSpeed = 0.18f;
    private const float MaximumKick = 3.5f;
    private const float DesktopKick = 0.55f;
    private const float InteractionDistance = 3f;
    private const float RemoteContactTolerance = 0.45f;
    private const int MaxPushAgeMilliseconds = 600;

    private const int Stopped = 0;
    private const int Starting = 1;
    private const int Balancing = 2;
    private const int Fell = 3;
    private const int Faulted = 4;
    private const int PoleLimit = 1;
    private const int RailLimit = 2;
    private const int NoOperation = 0;
    private const int RunningModel = 1;
    private const int ReadingLogits = 2;

    [UdonSynced]
    private int sharedPhase;

    [UdonSynced]
    private int sharedRound;

    [UdonSynced]
    private float sharedCartX;

    [UdonSynced]
    private float sharedPoleAngle;

    [UdonSynced]
    private int sharedFailure;

    [UdonSynced]
    private int sharedFallTime;

    private bool rigReady;
    private bool authority;
    private bool modelReady;
    private bool snapshotRetryQueued;
    private int epoch;
    private int pendingOperation;
    private int pendingEpoch;
    private int pendingSampleTick;
    private int lastSubmittedTick = -1;
    private int completedSteps;
    private int appliedAction;
    private int policySamples;
    private int totalPolicyAgeInTicks;
    private int latePolicySamples;

    // Gymnasium observation order: x, x velocity, pole angle, angular velocity.
    private readonly float[] plant = new float[4];
    private readonly float[] observation = new float[4];
    private readonly float[] logits = new float[2];

    private float pendingKick;
    private float physicsAccumulator;
    private float restartAt;
    private float nextSnapshotAt;

    private Vector3 cartRestInRail;
    private Quaternion poleRest;
    private float visualX;
    private float visualTheta;
    private float remoteFromX;
    private float remoteFromTheta;
    private float remoteInterpolation = 1f;
    private int seenRound = -1;
    private int seenPhase = -1;
    private int shownPhase = -1;

    private readonly Vector3[] lastHands = new Vector3[2];
    private readonly bool[] handTracked = new bool[2];
    private readonly bool[] handTouching = new bool[2];

    [HideInInspector]
    public int LastPolicyAgeInTicks;

    [HideInInspector]
    public int MaxPolicyAgeInTicks;

    private void Start()
    {
        if (
            binding == null
            || railOrigin == null
            || cartRoot == null
            || polePivot == null
            || !(railMetersPerUnit > 0f)
            || !(visiblePoleLength > 0f)
        )
        {
            Debug.LogError("CartPole: assign the binding, rail origin, cart root and pole pivot.");
            SetStatus("CartPole: 配線を確認してください");
            return;
        }

        cartRestInRail = railOrigin.InverseTransformPoint(cartRoot.position);
        poleRest = polePivot.localRotation;
        rigReady = true;
        ReceiveSnapshot();
    }

    private void Update()
    {
        if (!rigReady || !Networking.IsNetworkSettled)
            return;

        RefreshOwnership();
        float elapsed = Time.unscaledDeltaTime;
        if (authority)
        {
            if (sharedPhase == Balancing)
            {
                // Use the current authoritative pose for the local player's hands.
                ApplyPose(plant[0], plant[2]);
                SampleHands(elapsed);
            }
            UpdateAuthority(elapsed);
            ApplyPose(plant[0], plant[2]);
        }
        else
        {
            ReleaseModelIfIdle();
            remoteInterpolation = Mathf.Min(1f, remoteInterpolation + elapsed / SnapshotSeconds);
            ApplyPose(
                Mathf.Lerp(remoteFromX, sharedCartX, remoteInterpolation),
                Mathf.Lerp(remoteFromTheta, sharedPoleAngle, remoteInterpolation)
            );
            if (sharedPhase == Balancing)
                SampleHands(elapsed);
        }

        if (sharedPhase != Balancing)
            ClearHandTracking();
        UpdateStatus();
    }

    // UI buttons use these local custom events. Only the shared object's owner
    // runs the sim; pressing Start does not transfer ownership.
    public void StartExhibit()
    {
        if (NetworkCalling.InNetworkCall || !rigReady || !Networking.IsNetworkSettled)
            return;
        if (Networking.IsOwner(gameObject))
            StartIfStopped(Networking.LocalPlayer);
        else if (!Networking.IsClogged)
            SendCustomNetworkEvent(NetworkEventTarget.Owner, nameof(_ReceiveStart));
    }

    [NetworkCallable(maxEventsPerSecond: 1)]
    public void _ReceiveStart()
    {
        if (NetworkCalling.InNetworkCall)
            StartIfStopped(NetworkCalling.CallingPlayer);
    }

    private void StartIfStopped(VRCPlayerApi requester)
    {
        if (
            !rigReady
            || !Networking.IsNetworkSettled
            || !Networking.IsOwner(gameObject)
            || !IsNearRig(requester)
            || (sharedPhase != Stopped && sharedPhase != Faulted)
        )
            return;
        RefreshOwnership();
        StartRound();
    }

    public void StopExhibit()
    {
        if (
            NetworkCalling.InNetworkCall
            || !rigReady
            || !Networking.IsNetworkSettled
            || !Networking.IsOwner(gameObject)
            || sharedPhase == Stopped
        )
            return;
        LogPolicyDiagnostics();
        InvalidateTrial();
        sharedRound++;
        plant[0] = 0f;
        plant[2] = 0f;
        sharedPhase = Stopped;
        PublishSnapshot();
    }

    public void PushLeft()
    {
        if (!NetworkCalling.InNetworkCall)
            SendPush(-DesktopKick, false, Vector3.zero);
    }

    public void PushRight()
    {
        if (!NetworkCalling.InNetworkCall)
            SendPush(DesktopKick, false, Vector3.zero);
    }

    private void SendPush(float kick, bool hand, Vector3 point)
    {
        if (!rigReady || !Networking.IsNetworkSettled || sharedPhase != Balancing)
            return;
        if (Networking.IsOwner(gameObject))
        {
            AcceptPush(Networking.LocalPlayer, sharedRound, kick, hand, point);
            return;
        }
        if (Networking.IsClogged || NetworkCalling.GetQueuedEvents(this, nameof(_ReceivePush)) >= 2)
            return;
        SendCustomNetworkEvent(
            NetworkEventTarget.Owner,
            nameof(_ReceivePush),
            sharedRound,
            Networking.GetServerTimeInMilliseconds(),
            kick,
            hand,
            point
        );
    }

    [NetworkCallable(maxEventsPerSecond: 8)]
    public void _ReceivePush(int round, int sentAt, float kick, bool hand, Vector3 point)
    {
        if (!NetworkCalling.InNetworkCall)
            return;
        // The int subtraction is deliberately wrap-safe for a short window.
        int age = Networking.GetServerTimeInMilliseconds() - sentAt;
        if (age < -100 || age > MaxPushAgeMilliseconds)
            return;
        AcceptPush(NetworkCalling.CallingPlayer, round, kick, hand, point);
    }

    private void AcceptPush(VRCPlayerApi requester, int round, float kick, bool hand, Vector3 point)
    {
        if (
            !rigReady
            || !authority
            || !Networking.IsOwner(gameObject)
            || sharedPhase != Balancing
            || round != sharedRound
            || !IsNearRig(requester)
        )
            return;
        if (hand)
        {
            if (
                !(kick >= -MaximumKick && kick <= MaximumKick)
                || !(
                    DistanceSquaredToPole(point) <= RemoteContactTolerance * RemoteContactTolerance
                )
            )
                return;
        }
        else if (kick != -DesktopKick && kick != DesktopKick)
            return;

        // Clamp after summing so opposite pushes in one step can cancel.
        pendingKick += kick;
    }

    private bool IsNearRig(VRCPlayerApi player)
    {
        return Utilities.IsValid(player)
            && (player.GetPosition() - railOrigin.position).sqrMagnitude
                <= InteractionDistance * InteractionDistance;
    }

    private void SampleHands(float elapsed)
    {
        VRCPlayerApi player = Networking.LocalPlayer;
        if (
            !Utilities.IsValid(player)
            || !player.IsUserInVR()
            || !IsNearRig(player)
            || elapsed <= 0f
            || elapsed > 0.12f
        )
        {
            ClearHandTracking();
            return;
        }

        SampleHand(
            0,
            player.GetTrackingData(VRCPlayerApi.TrackingDataType.LeftHand).position,
            elapsed
        );
        SampleHand(
            1,
            player.GetTrackingData(VRCPlayerApi.TrackingDataType.RightHand).position,
            elapsed
        );
    }

    private void SampleHand(int hand, Vector3 position, float elapsed)
    {
        float squaredDistance = DistanceSquaredToPole(position);
        bool touchesNow = squaredDistance <= ArmContactRadius * ArmContactRadius;
        Vector3 previous = lastHands[hand];
        lastHands[hand] = position;
        if (!handTracked[hand])
        {
            handTracked[hand] = true;
            handTouching[hand] = touchesNow;
            return;
        }

        if (handTouching[hand])
        {
            handTouching[hand] = squaredDistance <= ArmReleaseRadius * ArmReleaseRadius;
            return;
        }

        handTouching[hand] = touchesNow;
        Vector3 delta = position - previous;
        float speed = Vector3.Dot(delta, railOrigin.right) / elapsed;
        if (Mathf.Abs(speed) < MinimumHandSpeed || delta.sqrMagnitude > 0.75f * 0.75f)
            return;

        Vector3 contact = position;
        bool touched = touchesNow;
        // Sample the swept hand so a fast swipe can hit between rendered frames.
        if (!touched)
        {
            int intervals = Mathf.Clamp(Mathf.CeilToInt(delta.magnitude / ArmContactRadius), 1, 8);
            for (int index = 1; index < intervals; index++)
            {
                contact = Vector3.Lerp(previous, position, (float)index / intervals);
                if (DistanceSquaredToPole(contact) <= ArmContactRadius * ArmContactRadius)
                {
                    touched = true;
                    break;
                }
            }
        }
        if (touched)
            SendPush(Mathf.Clamp(speed * HandKickScale, -MaximumKick, MaximumKick), true, contact);
    }

    private float DistanceSquaredToPole(Vector3 point)
    {
        // Ignore the lowest part of the rod, where it meets the cart.
        Vector3 axis = polePivot.up;
        Vector3 offset = point - polePivot.position;
        float along = Mathf.Clamp(
            Vector3.Dot(offset, axis),
            visiblePoleLength * 0.12f,
            visiblePoleLength
        );
        return (offset - axis * along).sqrMagnitude;
    }

    private void ClearHandTracking()
    {
        handTracked[0] = false;
        handTracked[1] = false;
        handTouching[0] = false;
        handTouching[1] = false;
    }

    public override void OnOwnershipTransferred(VRCPlayerApi player)
    {
        if (rigReady && Networking.IsNetworkSettled)
            RefreshOwnership();
    }

    private void RefreshOwnership()
    {
        bool nowOwner = Networking.IsOwner(gameObject);
        if (nowOwner == authority)
            return;

        authority = nowOwner;
        if (
            authority
            && (sharedPhase == Starting || sharedPhase == Balancing || sharedPhase == Fell)
        )
        {
            StartRound();
            return;
        }

        InvalidateTrial();
        if (!authority)
            ReceiveSnapshot();
    }

    private void InvalidateTrial()
    {
        epoch++;
        physicsAccumulator = 0f;
        pendingKick = 0f;
        appliedAction = 0;
        ClearHandTracking();
        // The binding still owns any pending callback. Keep its operation slot
        // until it drains, and ignore its result through the epoch check.
    }

    private void StartRound()
    {
        InvalidateTrial();
        sharedRound++;
        completedSteps = 0;
        lastSubmittedTick = -1;
        LastPolicyAgeInTicks = 0;
        MaxPolicyAgeInTicks = 0;
        policySamples = 0;
        totalPolicyAgeInTicks = 0;
        latePolicySamples = 0;
        plant[0] = 0f;
        plant[1] = 0f;
        plant[2] = (sharedRound & 1) == 0 ? 0.025f : -0.025f;
        plant[3] = 0f;
        sharedFailure = 0;
        sharedPhase = Starting;
        PublishSnapshot();
    }

    private void UpdateAuthority(float elapsed)
    {
        if (sharedPhase == Stopped || sharedPhase == Faulted)
        {
            ReleaseModelIfIdle();
            return;
        }

        if (sharedPhase == Fell)
        {
            if (Time.unscaledTime >= restartAt)
                StartRound();
            return;
        }

        if (sharedPhase == Starting)
        {
            if (pendingOperation != NoOperation)
                return;
            if (!modelReady)
            {
                int result;
                int status = binding.TryInitialize(out result);
                if (status != UdonclCartpoleBinding.StatusSuccess || result != 0)
                {
                    ReportModelFailure("Initialize", status, result);
                    return;
                }
                modelReady = true;
            }

            sharedPhase = Balancing;
            PublishSnapshot();
            StartPolicyIfReady();
            return;
        }

        physicsAccumulator = Mathf.Min(
            physicsAccumulator + elapsed,
            StepSeconds * MaxStepsPerFrame
        );
        int iterations = 0;
        while (physicsAccumulator >= StepSeconds && iterations < MaxStepsPerFrame)
        {
            physicsAccumulator -= StepSeconds;
            iterations++;
            // Apply the contact first so a policy sampled on this tick observes it.
            plant[3] += Mathf.Clamp(pendingKick, -MaximumKick, MaximumKick);
            pendingKick = 0f;
            StartPolicyIfReady();
            if (sharedPhase != Balancing)
                return;
            IntegratePlant(plant, appliedAction * ForceMagnitude);
            completedSteps++;
            bool poleFell = Mathf.Abs(plant[2]) > AngleLimit;
            if (poleFell || Mathf.Abs(plant[0]) > PositionLimit)
            {
                LogPolicyDiagnostics();
                InvalidateTrial();
                sharedPhase = Fell;
                sharedFailure = poleFell ? PoleLimit : RailLimit;
                sharedFallTime = Networking.GetServerTimeInMilliseconds();
                restartAt = Time.unscaledTime + RestartSeconds;
                PublishSnapshot();
                return;
            }
        }

        if (
            sharedPhase == Balancing
            && iterations != 0
            && Time.unscaledTime >= nextSnapshotAt
            && !Networking.IsClogged
        )
            PublishSnapshot();
    }

    private void IntegratePlant(float[] state, float force)
    {
        float theta = state[2];
        float thetaDot = state[3];
        float cosine = Mathf.Cos(theta);
        float sine = Mathf.Sin(theta);
        float temp = (force + PoleMassLength * thetaDot * thetaDot * sine) / TotalMass;
        float thetaAcceleration =
            (Gravity * sine - cosine * temp)
            / (HalfPoleLength * (4f / 3f - PoleMass * cosine * cosine / TotalMass));
        float xAcceleration = temp - PoleMassLength * thetaAcceleration * cosine / TotalMass;
        state[0] += StepSeconds * state[1];
        state[1] += StepSeconds * xAcceleration;
        state[2] += StepSeconds * thetaDot;
        state[3] += StepSeconds * thetaAcceleration;
    }

    private void StartPolicyIfReady()
    {
        if (
            sharedPhase != Balancing
            || pendingOperation != NoOperation
            || lastSubmittedTick == completedSteps
        )
            return;
        for (int index = 0; index < 4; index++)
            observation[index] = plant[index];
        // The training policy sees two steps of preview under the held force.
        // This stays independent of the fixed-step state and queued hand kicks.
        for (int step = 0; step < ObservationPreviewSteps; step++)
            IntegratePlant(observation, appliedAction * ForceMagnitude);
        int status = binding.TryWriteObservation(observation);
        if (status != UdonclCartpoleBinding.StatusSuccess)
        {
            ReportModelFailure("WriteObservation", status, 0);
            return;
        }

        lastSubmittedTick = completedSteps;
        pendingSampleTick = completedSteps;
        pendingEpoch = epoch;
        pendingOperation = RunningModel;
        status = binding.StartRun(this, nameof(_PolicyRunComplete));
        if (status != UdonclCartpoleBinding.StatusSuccess)
        {
            pendingOperation = NoOperation;
            ReportModelFailure("Run", status, 0);
        }
    }

    public void _PolicyRunComplete()
    {
        if (pendingOperation != RunningModel)
            return;
        pendingOperation = NoOperation;
        if (!IsCurrentPolicyCall())
            return;

        int result = 0;
        int status = binding.GetRunStatus();
        if (status == UdonclCartpoleBinding.StatusSuccess)
            status = binding.TryGetRunResult(out result);
        if (status != UdonclCartpoleBinding.StatusSuccess || result != 0)
        {
            ReportModelFailure("RunResult", status, result);
            return;
        }

        pendingOperation = ReadingLogits;
        status = binding.StartReadLogits(logits, this, nameof(_PolicyReadComplete));
        if (status != UdonclCartpoleBinding.StatusSuccess)
        {
            pendingOperation = NoOperation;
            ReportModelFailure("ReadLogits", status, 0);
        }
    }

    public void _PolicyReadComplete()
    {
        if (pendingOperation != ReadingLogits)
            return;
        pendingOperation = NoOperation;
        if (!IsCurrentPolicyCall())
            return;

        int status = binding.GetLastReadbackStatus();
        if (
            status != UdonclCartpoleBinding.StatusSuccess
            || !(Mathf.Abs(logits[0]) <= float.MaxValue && Mathf.Abs(logits[1]) <= float.MaxValue)
        )
        {
            ReportModelFailure("ReadLogitsResult", status, 0);
            return;
        }

        // Exact ties choose action zero, as in the Python/ONNX reference.
        appliedAction = logits[1] > logits[0] ? 1 : -1;
        LastPolicyAgeInTicks = completedSteps - pendingSampleTick;
        MaxPolicyAgeInTicks = Mathf.Max(MaxPolicyAgeInTicks, LastPolicyAgeInTicks);
        policySamples++;
        totalPolicyAgeInTicks += LastPolicyAgeInTicks;
        if (LastPolicyAgeInTicks > EvaluatedPolicyAgeInTicks)
            latePolicySamples++;
    }

    private bool IsCurrentPolicyCall()
    {
        return pendingEpoch == epoch
            && authority
            && Networking.IsOwner(gameObject)
            && sharedPhase == Balancing;
    }

    private void ReportModelFailure(string operation, int status, int result)
    {
        Debug.LogError("CartPole " + operation + ": binding=" + status + ", ONNX=" + result);
        LogPolicyDiagnostics();
        InvalidateTrial();
        sharedPhase = Faulted;
        PublishSnapshot();
    }

    private void LogPolicyDiagnostics()
    {
        if (!logPolicyDiagnostics || policySamples == 0)
            return;

        Debug.Log(
            "CartPole policy action age: samples="
                + policySamples
                + ", meanTicks="
                + ((float)totalPolicyAgeInTicks / policySamples)
                + ", maxTicks="
                + MaxPolicyAgeInTicks
                + ", samplesOverThreeTicks="
                + latePolicySamples
        );
    }

    private void ReleaseModelIfIdle()
    {
        if (!modelReady || pendingOperation != NoOperation)
            return;
        int result;
        int status = binding.TryDispose(out result);
        if (status == UdonclCartpoleBinding.StatusBusy)
            return;
        modelReady = false;
        if (status != UdonclCartpoleBinding.StatusSuccess || result != 0)
            Debug.LogError("CartPole Dispose: binding=" + status + ", ONNX=" + result);
    }

    private void PublishSnapshot()
    {
        sharedCartX = plant[0];
        sharedPoleAngle = plant[2];
        nextSnapshotAt = Time.unscaledTime + SnapshotSeconds;
        RequestSerialization();
    }

    public override void OnPostSerialization(SerializationResult result)
    {
        if (result.success || !authority || snapshotRetryQueued)
            return;
        snapshotRetryQueued = true;
        SendCustomEventDelayedSeconds(nameof(_RetrySnapshot), 0.5f);
    }

    public void _RetrySnapshot()
    {
        snapshotRetryQueued = false;
        if (authority && Networking.IsOwner(gameObject))
            PublishSnapshot();
    }

    public override void OnDeserialization()
    {
        if (rigReady && !Networking.IsOwner(gameObject))
            ReceiveSnapshot();
    }

    private void ReceiveSnapshot()
    {
        bool newPhase = sharedRound != seenRound || sharedPhase != seenPhase;
        seenRound = sharedRound;
        seenPhase = sharedPhase;
        remoteFromX = visualX;
        remoteFromTheta = visualTheta;
        remoteInterpolation = newPhase ? 1f : 0f;
        if (newPhase)
        {
            ClearHandTracking();
            ApplyPose(sharedCartX, sharedPoleAngle);
        }
    }

    private void ApplyPose(float cartX, float poleAngle)
    {
        visualX = cartX;
        visualTheta = poleAngle;
        cartRoot.position =
            railOrigin.TransformPoint(cartRestInRail)
            + railOrigin.right * (cartX * railMetersPerUnit);
        if (sharedPhase == Fell && sharedFailure == PoleLimit)
        {
            // Failure is decided at 12 degrees. Show the pole dropping after
            // that threshold; use a shared start time for the visual effect.
            int age = Networking.GetServerTimeInMilliseconds() - sharedFallTime;
            float progress = Mathf.Clamp01(age / FallAnimationMilliseconds);
            float lyingAngle = poleAngle < 0f ? -Mathf.PI * 0.5f : Mathf.PI * 0.5f;
            poleAngle = Mathf.Lerp(poleAngle, lyingAngle, progress * progress);
        }
        polePivot.localRotation = poleRest * Quaternion.Euler(0f, 0f, -poleAngle * Mathf.Rad2Deg);
    }

    private void UpdateStatus()
    {
        if (sharedPhase == shownPhase)
            return;
        shownPhase = sharedPhase;
        if (sharedPhase == Starting)
            SetStatus("CartPole: ONNX 準備中");
        else if (sharedPhase == Balancing)
            SetStatus("CartPole: バランス中");
        else if (sharedPhase == Fell)
            SetStatus(
                sharedFailure == RailLimit
                    ? "CartPole: レール端に到達。再開します。"
                    : "CartPole: 棒が倒れました。再開します。"
            );
        else if (sharedPhase == Faulted)
            SetStatus("CartPole: 推論エラー。開始を押して再試行。");
        else
            SetStatus("CartPole: 開始を押してください");
    }

    private void SetStatus(string value)
    {
        if (statusLabel != null)
            statusLabel.text = value;
    }
}
