using System;
using System.IO;
using Lemolatoon.Udoncl.Generated;
using UdonSharpEditor;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using VRC.SDK3.Components;
using VRC.SDKBase;

public static class WaterOilStage
{
    private const string ExhibitName = "Water and Oil MD";
    private const string BindingPath =
        "Assets/udoncl-generated/water_oil_md/Prefabs/UdonclWaterOilMdBinding.prefab";

    [MenuItem("Tools/udoncl/Assemble Water and Oil at Selected Dock")]
    private static void Assemble()
    {
        Transform anchor = Selection.activeTransform;
        if (
            EditorApplication.isPlayingOrWillChangePlaymode
            || anchor == null
            || !anchor.gameObject.scene.IsValid()
        )
            throw new InvalidOperationException(
                "Select a dock transform in the open scene in Edit Mode."
            );

        Scene scene = anchor.gameObject.scene;
        foreach (GameObject existing in scene.GetRootGameObjects())
        {
            if (existing.name == ExhibitName)
                throw new InvalidOperationException(
                    "The selected scene already has a water and oil exhibit."
                );
        }

        var bindingPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(BindingPath);
        Shader shader = Shader.Find("UdonCL/Water and Oil Liquid");
        if (
            bindingPrefab == null
            || bindingPrefab.GetComponentInChildren<UdonclWaterOilMdBinding>(true) == null
            || shader == null
        )
            throw new InvalidOperationException(
                "Import the full water_oil_md artifact and accompanying liquid shader first."
            );

        string shaderPath = AssetDatabase.GetAssetPath(shader);
        if (
            string.IsNullOrEmpty(shaderPath)
            || !shaderPath.StartsWith("Assets/", StringComparison.Ordinal)
        )
            throw new InvalidOperationException(
                "Copy the liquid shader into the project's Assets folder before assembling the exhibit."
            );

        string materialPath = Path.ChangeExtension(shaderPath, ".mat");
        Material material = AssetDatabase.LoadAssetAtPath<Material>(materialPath);
        if (material == null)
        {
            material = new Material(shader);
            AssetDatabase.CreateAsset(material, materialPath);
        }
        else if (material.shader != shader)
            throw new InvalidOperationException(
                "The exhibit material path contains an asset for a different shader."
            );

        Undo.IncrementCurrentGroup();
        int undoGroup = Undo.GetCurrentGroup();
        Undo.SetCurrentGroupName("Assemble Water and Oil");
        var root = new GameObject(ExhibitName);
        SceneManager.MoveGameObjectToScene(root, scene);
        Undo.RegisterCreatedObjectUndo(root, "Create Water and Oil");
        root.transform.SetPositionAndRotation(anchor.position, anchor.rotation);

        Transform dock = Child(root.transform, "Dock");
        Transform pickupRoot = Child(root.transform, "Container Pickup");
        Transform moving = Child(pickupRoot, "Moving Display");
        Vector3 dimensions = new Vector3(0.22f, 0.30f, 0.14f);
        int interactive = LayerMask.NameToLayer("Interactive");
        if (interactive >= 0)
            pickupRoot.gameObject.layer = interactive;
        var pickupObject = pickupRoot.gameObject;
        pickupObject.AddComponent<BoxCollider>().size = dimensions;
        var body = pickupObject.AddComponent<Rigidbody>();
        body.useGravity = false;
        body.isKinematic = true;
        var objectSync = pickupObject.AddComponent<VRCObjectSync>();
        var pickup = pickupObject.AddComponent<VRCPickup>();
        pickup.AutoHold = VRC_Pickup.AutoHoldMode.Yes;
        pickup.InteractionText = "Pick up water and oil";
        pickup.UseText = "Shake";
        pickup.DisallowTheft = true;

        var proxy = GameObject.CreatePrimitive(PrimitiveType.Cube);
        proxy.name = "Liquid volume proxy";
        proxy.transform.SetParent(moving, false);
        proxy.transform.localScale = dimensions;
        UnityEngine.Object.DestroyImmediate(proxy.GetComponent<Collider>());
        var renderer = proxy.GetComponent<MeshRenderer>();
        renderer.sharedMaterial = material;
        renderer.shadowCastingMode = ShadowCastingMode.Off;
        renderer.receiveShadows = false;
        renderer.enabled = false;

        var bindingObject = (GameObject)
            PrefabUtility.InstantiatePrefab(bindingPrefab, root.transform);
        var exhibit = pickupObject.AddUdonSharpComponent<WaterOilExhibit>();
        var fields = new SerializedObject(exhibit);
        fields.FindProperty("binding").objectReferenceValue =
            bindingObject.GetComponentInChildren<UdonclWaterOilMdBinding>(true);
        fields.FindProperty("body").objectReferenceValue = body;
        fields.FindProperty("pickup").objectReferenceValue = pickup;
        fields.FindProperty("objectSync").objectReferenceValue = objectSync;
        fields.FindProperty("dock").objectReferenceValue = dock;
        fields.FindProperty("movingDisplay").objectReferenceValue = moving;
        fields.FindProperty("liquidRenderer").objectReferenceValue = renderer;
        fields.FindProperty("liquidMaterial").objectReferenceValue = material;
        fields.ApplyModifiedProperties();
        UdonSharpEditorUtility.CopyProxyToUdon(exhibit);

        var reset = GameObject.CreatePrimitive(PrimitiveType.Cube).transform;
        reset.name = "Reset Water and Oil";
        reset.SetParent(root.transform, false);
        reset.localPosition = new Vector3(0.19f, -0.10f, -0.03f);
        reset.localScale = new Vector3(0.09f, 0.06f, 0.08f);
        if (interactive >= 0)
            reset.gameObject.layer = interactive;
        var resetBehaviour = reset.gameObject.AddUdonSharpComponent<WaterOilReset>();
        var resetFields = new SerializedObject(resetBehaviour);
        resetFields.FindProperty("exhibit").objectReferenceValue = exhibit;
        resetFields.ApplyModifiedProperties();
        UdonSharpEditorUtility.CopyProxyToUdon(resetBehaviour);
        var resetBacking = UdonSharpEditorUtility.GetBackingUdonBehaviour(resetBehaviour);
        resetBacking.interactText = "Reset water and oil";
        resetBacking.proximity = 2f;
        EditorUtility.SetDirty(resetBacking);

        Undo.CollapseUndoOperations(undoGroup);
        EditorSceneManager.MarkSceneDirty(scene);
        Selection.activeGameObject = root;
    }

    private static Transform Child(Transform parent, string name)
    {
        var child = new GameObject(name).transform;
        child.SetParent(parent, false);
        return child;
    }
}
