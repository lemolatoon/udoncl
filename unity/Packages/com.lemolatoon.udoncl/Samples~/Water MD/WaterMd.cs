using Lemolatoon.Udoncl.Generated;
using UdonSharp;
using UnityEngine;
using VRC.SDK3.UdonNetworkCalling;
using VRC.SDKBase;
using VRC.Udon.Common.Interfaces;

// Melts an ice block of 4096 mW water molecules with the players' hands.
// Every player runs the dynamics of examples/water-md on their own GPU and
// draws them from the binding's Device buffers; the particles themselves are
// never synced. The owner turns the hands of every player (and the optional
// heaters) into the 8 x 8 x 8 grid of target temperatures and periodically
// measures the liquid fraction of every cell; both are synced, so a player
// who joins late pre-melts the cells that melted before they came.
//
// The exhibit idles until a player sends _StartWater; the owner then starts
// a run that every player initializes. _StopWater (owner only) ends it, and
// _HeatWater melts the block and holds a warm bath, or heats a spot if a
// desktop heater is assigned.
//
// Put this behaviour on a GameObject with a MeshFilter and a MeshRenderer
// whose material uses "UdonCL/Samples/Water MD Particles". The box
// [0, 108] x [0, 112] x [0, 72] angstrom starts at the GameObject's origin
// and spans 108 x 112 x 72 times metresPerAngstrom in its local space.
[UdonBehaviourSyncMode(BehaviourSyncMode.Manual)]
public class WaterMd : UdonSharpBehaviour
{
    // The grid and the box of examples/water-md/water_md.h.
    private const int Grid = 8;
    private const int Cells = 512;
    private const int Molecules = 4096;
    private const float BoxX = 108.0f;
    private const float BoxY = 112.0f;
    private const float BoxZ = 72.0f;

    // The hottest target the Host accepts (0.1 K units).
    private const int MaxTemperature = 10000;

    // A late joiner pre-melts only when a cell is above this per-mille
    // fraction, as initialize_from_liquid_fraction heats only those cells.
    private const int PremeltLiquid = 500;
    private const int ClSuccess = 0;

    // The grid initialize starts the Host with (0.1 K units, 200 K).
    private const int InitialTemperature = 2000;
    private const int DesktopMeltSteps = 500;
    private const int DesktopHoldTemperature = 3000;
    private const int NoRun = -1;
    private const float ButtonRequestInterval = 1.0f;

    [SerializeField]
    private UdonclWaterMdBinding binding;

    [Tooltip("Metres per angstrom: 0.01 makes the box 1.08 x 1.12 x 0.72 m.")]
    [SerializeField]
    private float metresPerAngstrom = 0.01f;

    [Tooltip("10 fs steps per frame; each step is three Device dispatches.")]
    [SerializeField]
    private int stepsPerFrame = 2;

    [SerializeField]
    private int seed = 1;

    [Tooltip(
        "Target of an unheated cell in 0.1 K; 2000 (200 K) holds the ice under the Host's"
            + " default gravity. At 230 K the small block's surface keeps premelting."
    )]
    [SerializeField]
    private int baseTemperature = 2000;

    [Tooltip("Target of a cell near a hand in 0.1 K; 4500 (450 K) melts it in about 5 ps.")]
    [SerializeField]
    private int heatTemperature = 4500;

    [Tooltip("Cells within this distance (m) of a hand or heater are heated.")]
    [SerializeField]
    private float heatRadius = 0.075f;

    [Tooltip("More heat sources besides the players' hands, for example a test transform.")]
    [SerializeField]
    private Transform[] heaters = new Transform[0];

    [Tooltip("Set a local Heat source. Leave empty to melt the whole block.")]
    [SerializeField]
    private Transform desktopHeater;

    [Tooltip("Seconds of heating per Heat press when a Desktop Heater is assigned.")]
    [SerializeField]
    private float desktopHeatSeconds = 6.0f;

    [Tooltip("Seconds between the owner's updates of the heated cells.")]
    [SerializeField]
    private float gridInterval = 0.25f;

    [Tooltip("Seconds between measurements of the liquid fraction.")]
    [SerializeField]
    private float measureInterval = 5.0f;

    // The target temperature of every cell (0.1 K, cell ix + 8 iy + 64 iz)
    // and the last liquid fraction the owner measured (per mille).
    [UdonSynced]
    private int[] syncedGrid = new int[Cells];

    [UdonSynced]
    private int[] syncedFraction = new int[Cells];

    [UdonSynced]
    private bool fractionMeasured;

    [UdonSynced]
    private bool desktopBathWarm;

    [UdonSynced]
    private bool running;

    // Start increments this even if a client has not received the preceding Stop.
    [UdonSynced]
    private int runId;

    private int localRunId = NoRun;
    private bool ready;
    private bool disabled;
    private bool initialized;
    private bool failed;

    // A Start* command of this behaviour has not completed yet. It is set
    // before the call: Start* may run the whole export and send the
    // completion event, which clears it, before it returns.
    private bool inFlight;

    // The grid the Host has; a different synced grid is uploaded.
    private int[] appliedGrid;
    private bool gridPending;

    // The arrays a pending command reads; untouched until it completes.
    private int[] uploadGrid;
    private int[] uploadFraction;
    private int[] scratchGrid;

    private bool lateJoinPending;
    private bool measurePending;
    private float nextMeasureTime;
    private float nextGridTime;
    private float nextStartRequest;
    private float nextHeatRequest;
    private float desktopHeatUntil;
    private int desktopMeltRemaining;
    private VRCPlayerApi[] players;
    private MeshRenderer displayRenderer;
    private Mesh displayMesh;
    private Material material;

    private void OnEnable()
    {
        disabled = false;
        SetDisplay(false);
        SendCustomEventDelayedFrames(nameof(_EnableWater), 1);
    }

    public void _EnableWater()
    {
        if (disabled)
            return;
        ready = true;
        SetDisplay(initialized && IsCurrentRun());
    }

    private void OnDisable()
    {
        ready = false;
        disabled = true;
        SetDisplay(false);
        _DisposeDisabledWater();
    }

    public void _DisposeDisabledWater()
    {
        if (!disabled)
            return;
        if (inFlight || !DisposeWater())
            SendCustomEventDelayedFrames(nameof(_DisposeDisabledWater), 1);
        else
            localRunId = NoRun;
    }

    private bool DisposeWater()
    {
        if (!initialized)
            return true;
        int openclStatus;
        int status = binding.TryDispose(out openclStatus);
        if (status == UdonclWaterMdBinding.StatusBusy)
            return false;
        initialized = false;
        Succeeded("Dispose", status, openclStatus);
        return true;
    }

    // The button requests Start from the current owner without taking ownership.
    public void _StartWater()
    {
        if (!ready || running || !Networking.IsNetworkSettled || Time.time < nextStartRequest)
            return;
        nextStartRequest = Time.time + ButtonRequestInterval;
        if (Networking.IsOwner(gameObject))
            _ReceiveWaterStart(runId);
        else
            SendCustomNetworkEvent(NetworkEventTarget.Owner, nameof(_ReceiveWaterStart), runId);
    }

    [NetworkCallable(maxEventsPerSecond: 1)]
    public void _ReceiveWaterStart(int expectedRunId)
    {
        if (
            !ready
            || !Networking.IsNetworkSettled
            || !Networking.IsOwner(gameObject)
            || running
            || expectedRunId != runId
        )
            return;
        int cold = Mathf.Clamp(baseTemperature, 0, MaxTemperature);
        for (int cell = 0; cell < Cells; cell++)
        {
            syncedGrid[cell] = cold;
            syncedFraction[cell] = 0;
        }
        fractionMeasured = false;
        desktopHeatUntil = 0.0f;
        desktopBathWarm = false;
        desktopMeltRemaining = 0;
        runId++;
        running = true;
        RequestSerialization();
    }

    // The underscore keeps this local UI event out of legacy network events.
    public void _StopWater()
    {
        if (!Networking.IsOwner(gameObject) || !running)
            return;
        running = false;
        desktopHeatUntil = 0.0f;
        desktopBathWarm = false;
        desktopMeltRemaining = 0;
        SetDisplay(false);
        RequestSerialization();
    }

    public void _HeatWater()
    {
        if (!running || !Networking.IsNetworkSettled || Time.time < nextHeatRequest)
            return;
        nextHeatRequest = Time.time + ButtonRequestInterval;
        if (Networking.IsOwner(gameObject))
            _ReceiveDesktopHeat(runId);
        else
            SendCustomNetworkEvent(NetworkEventTarget.Owner, nameof(_ReceiveDesktopHeat), runId);
    }

    [NetworkCallable(maxEventsPerSecond: 1)]
    public void _ReceiveDesktopHeat(int expectedRunId)
    {
        if (
            !initialized
            || failed
            || !Networking.IsOwner(gameObject)
            || !IsCurrentRun()
            || expectedRunId != runId
        )
            return;
        if (desktopHeater != null)
        {
            if (Time.time >= desktopHeatUntil)
                desktopHeatUntil = Time.time + Mathf.Clamp(desktopHeatSeconds, 0.5f, 30.0f);
            return;
        }
        if (desktopMeltRemaining > 0)
            return;
        desktopMeltRemaining = DesktopMeltSteps;
        nextGridTime = Time.time;
        if (!desktopBathWarm)
        {
            desktopBathWarm = true;
            RequestSerialization();
        }
    }

    private bool IsCurrentRun()
    {
        return ready && running && localRunId == runId;
    }

    private void InitializeWater()
    {
        if (binding == null)
        {
            failed = true;
            Debug.LogError("Water MD: assign the UdonclWaterMdBinding instance.");
            return;
        }
        if (appliedGrid == null)
        {
            appliedGrid = new int[Cells];
            uploadGrid = new int[Cells];
            uploadFraction = new int[Cells];
            scratchGrid = new int[Cells];
            players = new VRCPlayerApi[82];
        }
        for (int cell = 0; cell < Cells; cell++)
            appliedGrid[cell] = InitialTemperature;

        // Initialize builds the ice block at rest at 200 K everywhere.
        inFlight = true;
        int status = binding.StartInitialize(seed, this, nameof(_OnWaterInitialized));
        Started("StartInitialize", status);
    }

    public void _OnWaterInitialized()
    {
        inFlight = false;
        int openclStatus = ClSuccess;
        int status = binding.GetInitializeStatus();
        if (status == UdonclWaterMdBinding.StatusSuccess)
            status = binding.TryGetInitializeResult(out openclStatus);
        if (!Succeeded("Initialize", status, openclStatus))
            return;
        initialized = true;
        if (!IsCurrentRun())
            return;
        BindDisplay();
        SetDisplay(true);
        // The Host starts at 200 K everywhere; upload any other grid.
        CheckGrid();
        // Take the latest measured fraction at initialization, including
        // when local GPU commands from an old run delayed this start.
        if (desktopBathWarm)
            lateJoinPending = true;
        else if (fractionMeasured)
        {
            for (int cell = 0; cell < Cells; cell++)
            {
                if (syncedFraction[cell] <= PremeltLiquid)
                    continue;
                lateJoinPending = true;
                break;
            }
        }
        nextMeasureTime = Time.time + measureInterval;
        nextGridTime = Time.time;
    }

    private void SetDisplay(bool visible)
    {
        if (displayRenderer == null)
            displayRenderer = GetComponent<MeshRenderer>();
        if (displayRenderer != null && displayRenderer.enabled != visible)
            displayRenderer.enabled = visible;
    }

    // Builds the quad mesh the shader draws from vertex ids, and hands the
    // Device buffers to the material.
    private void BindDisplay()
    {
        MeshFilter filter = GetComponent<MeshFilter>();
        if (filter == null || displayRenderer == null)
        {
            Debug.LogWarning(
                "Water MD: add a MeshFilter and a MeshRenderer to draw the molecules."
            );
            return;
        }
        if (displayMesh == null)
        {
            displayMesh = new Mesh();
            displayMesh.vertices = new Vector3[Molecules * 4];
            int[] triangles = new int[Molecules * 6];
            for (int molecule = 0; molecule < Molecules; molecule++)
            {
                int vertex = molecule * 4;
                int index = molecule * 6;
                triangles[index] = vertex;
                triangles[index + 1] = vertex + 1;
                triangles[index + 2] = vertex + 2;
                triangles[index + 3] = vertex;
                triangles[index + 4] = vertex + 2;
                triangles[index + 5] = vertex + 3;
            }
            displayMesh.triangles = triangles;
            Vector3 size = new Vector3(BoxX, BoxY, BoxZ) * metresPerAngstrom;
            displayMesh.bounds = new Bounds(size * 0.5f, size);
            filter.sharedMesh = displayMesh;
        }

        binding.EnsureDeviceBuffersCreated();
        if (material == null)
            material = displayRenderer.material;
        material.SetTexture("_Particles", binding.GetParticlesTexture());
        material.SetTexture("_Order", binding.GetOrderTexture());
        material.SetFloat("_ParticlesWidth", (float)UdonclWaterMdBinding.ParticlesTextureWidth);
        material.SetFloat("_OrderWidth", (float)UdonclWaterMdBinding.OrderTextureWidth);
        material.SetFloat("_AngstromScale", metresPerAngstrom);
        material.SetFloat("_OrderValid", 0.0f);
    }

    private void Update()
    {
        if (!ready)
            return;
        if (!IsCurrentRun())
        {
            SetDisplay(false);
            // Retire the old Host after its callback, even if a Start for a
            // replacement run arrived before this client saw the Stop.
            if (inFlight || !DisposeWater() || !running)
                return;
            localRunId = runId;
            gridPending = false;
            lateJoinPending = false;
            measurePending = false;
            failed = false;
        }
        if (failed)
            return;
        if (!initialized)
        {
            if (!inFlight)
                InitializeWater();
            return;
        }
        if (Networking.IsOwner(gameObject) && Time.time >= nextGridTime)
        {
            nextGridTime = Time.time + gridInterval;
            UpdateHeatedCells();
        }
        if (Time.time >= nextMeasureTime)
        {
            nextMeasureTime = Time.time + measureInterval;
            measurePending = true;
        }
        if (inFlight)
            return;

        // One command at a time: the grid first, then a late join's
        // pre-melt (after the grid, as the Host keeps the grid for the cells
        // it does not melt), then a measurement, and otherwise steps. A
        // command the binding refuses with StatusBusy is retried next frame.
        // Every command is marked in flight, and its pending flag cleared,
        // before Start*: its completion event may run inside the call and
        // set the flags for the next command.
        int status;
        if (gridPending)
        {
            for (int cell = 0; cell < Cells; cell++)
                uploadGrid[cell] = syncedGrid[cell];
            gridPending = false;
            inFlight = true;
            status = binding.StartSetTemperatureGrid(uploadGrid, this, nameof(_OnGridSet));
            if (!Started("StartSetTemperatureGrid", status))
                gridPending = true;
        }
        else if (lateJoinPending)
        {
            for (int cell = 0; cell < Cells; cell++)
                uploadFraction[cell] = desktopBathWarm ? 1000 : syncedFraction[cell];
            lateJoinPending = false;
            inFlight = true;
            status = binding.StartInitializeFromLiquidFraction(
                uploadFraction,
                this,
                nameof(_OnPremelted)
            );
            if (!Started("StartInitializeFromLiquidFraction", status))
                lateJoinPending = true;
        }
        else if (measurePending)
        {
            measurePending = false;
            inFlight = true;
            status = binding.StartMeasureLiquidFraction(this, nameof(_OnMeasured));
            if (!Started("StartMeasureLiquidFraction", status))
                measurePending = true;
        }
        else
        {
            inFlight = true;
            status = binding.StartStep(stepsPerFrame, this, nameof(_OnStepped));
            Started("StartStep", status);
        }
    }

    // True when the command started; inFlight was set before the call, and
    // the completion event clears it, possibly already inside the call.
    // Otherwise no command is in flight: StatusBusy leaves the command for
    // the next frame, and any other status stops the sample.
    private bool Started(string command, int status)
    {
        if (status == UdonclWaterMdBinding.StatusSuccess)
            return true;
        inFlight = false;
        if (status != UdonclWaterMdBinding.StatusBusy)
            Fail(command, status, ClSuccess);
        return false;
    }

    private bool Succeeded(string command, int status, int openclStatus)
    {
        if (status == UdonclWaterMdBinding.StatusSuccess && openclStatus == ClSuccess)
            return true;
        Fail(command, status, openclStatus);
        return false;
    }

    private void Fail(string command, int status, int openclStatus)
    {
        failed = true;
        Debug.LogError(
            "Water MD: "
                + command
                + " failed with status "
                + status
                + " and OpenCL status "
                + openclStatus
        );
    }

    public void _OnStepped()
    {
        inFlight = false;
        int openclStatus = ClSuccess;
        int status = binding.GetStepStatus();
        if (status == UdonclWaterMdBinding.StatusSuccess)
            status = binding.TryGetStepResult(out openclStatus);
        if (
            !Succeeded("Step", status, openclStatus)
            || desktopMeltRemaining <= 0
            || !IsCurrentRun()
            || !Networking.IsOwner(gameObject)
            || appliedGrid[0] != Mathf.Clamp(heatTemperature, 0, MaxTemperature)
        )
            return;
        desktopMeltRemaining = Mathf.Max(0, desktopMeltRemaining - stepsPerFrame);
        if (desktopMeltRemaining == 0)
            nextGridTime = Time.time;
    }

    public void _OnGridSet()
    {
        inFlight = false;
        int openclStatus = ClSuccess;
        int status = binding.GetSetTemperatureGridStatus();
        if (status == UdonclWaterMdBinding.StatusSuccess)
            status = binding.TryGetSetTemperatureGridResult(out openclStatus);
        if (!Succeeded("SetTemperatureGrid", status, openclStatus) || !IsCurrentRun())
            return;
        for (int cell = 0; cell < Cells; cell++)
            appliedGrid[cell] = uploadGrid[cell];
        // The synced grid may have changed again meanwhile.
        CheckGrid();
    }

    public void _OnPremelted()
    {
        inFlight = false;
        int openclStatus = ClSuccess;
        int status = binding.GetInitializeFromLiquidFractionStatus();
        if (status == UdonclWaterMdBinding.StatusSuccess)
            status = binding.TryGetInitializeFromLiquidFractionResult(out openclStatus);
        if (Succeeded("InitializeFromLiquidFraction", status, openclStatus) && IsCurrentRun())
            Debug.Log("Water MD: pre-melted the cells that melted before this player joined.");
    }

    public void _OnMeasured()
    {
        inFlight = false;
        int openclStatus = ClSuccess;
        int status = binding.GetMeasureLiquidFractionStatus();
        if (status == UdonclWaterMdBinding.StatusSuccess)
            status = binding.TryGetMeasureLiquidFractionResult(out openclStatus);
        if (!Succeeded("MeasureLiquidFraction", status, openclStatus) || !IsCurrentRun())
            return;
        // The order texture now holds the order of every molecule.
        if (material != null)
            material.SetFloat("_OrderValid", 1.0f);
        if (!Networking.IsOwner(gameObject))
            return;
        status = binding.TryReadLiquidFraction(syncedFraction, out openclStatus);
        if (!Succeeded("ReadLiquidFraction", status, openclStatus))
            return;
        fractionMeasured = true;
        RequestSerialization();
    }

    public override void OnDeserialization()
    {
        if (!IsCurrentRun())
        {
            SetDisplay(false);
            return;
        }
        CheckGrid();
    }

    public override void OnOwnershipTransferred(VRCPlayerApi player)
    {
        // The new owner keeps the warm-bath mode and measures from now on.
        desktopHeatUntil = 0.0f;
        desktopMeltRemaining = 0;
    }

    // Uploads the synced grid if the Host has another one.
    private void CheckGrid()
    {
        if (!initialized || !IsCurrentRun())
            return;
        gridPending = false;
        for (int cell = 0; cell < Cells; cell++)
        {
            if (syncedGrid[cell] != appliedGrid[cell])
            {
                gridPending = true;
                return;
            }
        }
    }

    // The owner heats the cells near every player's hands and the heaters,
    // and syncs the grid when it changed.
    private void UpdateHeatedCells()
    {
        bool melting = desktopMeltRemaining > 0;
        int ambient = Mathf.Clamp(
            melting ? heatTemperature
                : desktopBathWarm ? DesktopHoldTemperature
                : baseTemperature,
            0,
            MaxTemperature
        );
        for (int cell = 0; cell < Cells; cell++)
            scratchGrid[cell] = ambient;

        if (!melting)
            ApplyLocalHeaters();

        // The owner's grid is whatever it computes now.
        bool changed = false;
        for (int cell = 0; cell < Cells; cell++)
        {
            if (scratchGrid[cell] != syncedGrid[cell])
            {
                syncedGrid[cell] = scratchGrid[cell];
                changed = true;
            }
        }
        if (!changed)
            return;
        RequestSerialization();
        CheckGrid();
    }

    private void ApplyLocalHeaters()
    {
        int count = VRCPlayerApi.GetPlayerCount();
        if (count > players.Length)
            players = new VRCPlayerApi[count];
        VRCPlayerApi.GetPlayers(players);
        for (int index = 0; index < count; index++)
        {
            VRCPlayerApi player = players[index];
            if (!Utilities.IsValid(player))
                continue;
            HeatAround(player.GetBonePosition(HumanBodyBones.LeftHand));
            HeatAround(player.GetBonePosition(HumanBodyBones.RightHand));
        }
        for (int index = 0; index < heaters.Length; index++)
        {
            if (heaters[index] != null)
                HeatAround(heaters[index].position);
        }
        if (desktopHeater != null && Time.time < desktopHeatUntil)
            HeatAround(desktopHeater.position);
    }

    // Heats every cell whose box overlaps the cube of heatRadius around a
    // world position.
    private void HeatAround(Vector3 world)
    {
        // A missing bone reports the origin.
        if (world == Vector3.zero)
            return;
        Vector3 local = transform.InverseTransformPoint(world) / metresPerAngstrom;
        float radius = heatRadius / metresPerAngstrom;
        int lowX = CellIndex(local.x - radius, BoxX);
        int highX = CellIndex(local.x + radius, BoxX);
        int lowY = CellIndex(local.y - radius, BoxY);
        int highY = CellIndex(local.y + radius, BoxY);
        int lowZ = CellIndex(local.z - radius, BoxZ);
        int highZ = CellIndex(local.z + radius, BoxZ);
        // Entirely outside the box.
        if (lowX > Grid - 1 || highX < 0 || lowY > Grid - 1 || highY < 0)
            return;
        if (lowZ > Grid - 1 || highZ < 0)
            return;
        int heat = Mathf.Clamp(heatTemperature, 0, MaxTemperature);
        for (int iz = Mathf.Max(lowZ, 0); iz <= Mathf.Min(highZ, Grid - 1); iz++)
        {
            for (int iy = Mathf.Max(lowY, 0); iy <= Mathf.Min(highY, Grid - 1); iy++)
            {
                for (int ix = Mathf.Max(lowX, 0); ix <= Mathf.Min(highX, Grid - 1); ix++)
                    scratchGrid[ix + Grid * iy + Grid * Grid * iz] = heat;
            }
        }
    }

    // The cell along one axis of a coordinate in angstrom; outside the box
    // it is below 0 or above Grid - 1.
    private int CellIndex(float coordinate, float extent)
    {
        return Mathf.FloorToInt(coordinate * Grid / extent);
    }
}
