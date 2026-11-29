<#
.SYNOPSIS
Compiles the standalone driver and the generated binding against installed SDK assemblies.
.DESCRIPTION
Pass a Unity Editor installation directory, a prepared Worlds SDK project with
ScriptAssemblies already present, and the generated UdonCL artifact. Writes
only to OutputDirectory. This runs C# type checking without opening Unity.
#>
param(
    [Parameter(Mandatory)][string]$UnityEditorDirectory,
    [Parameter(Mandatory)][string]$SdkProjectDirectory,
    [Parameter(Mandatory)][string]$ArtifactDirectory,
    [Parameter(Mandatory)][string]$OutputDirectory
)

$ErrorActionPreference = "Stop"
$unity = Join-Path $UnityEditorDirectory 'Data/Managed/UnityEngine'
$project = (Resolve-Path -LiteralPath $SdkProjectDirectory).Path
$scriptAssemblies = Join-Path $project 'Library/ScriptAssemblies'
$basePlugins = Join-Path $project 'Packages/com.vrchat.base/Runtime/VRCSDK/Plugins'
$worldsPlugins = Join-Path $project 'Packages/com.vrchat.worlds/Runtime/VRCSDK/Plugins'
$udonPlugins = Join-Path $project 'Packages/com.vrchat.worlds/Runtime/Udon/External'
$sources = @(
    (Join-Path $PSScriptRoot '../unity/WaterOilExhibit.cs')
    (Join-Path $PSScriptRoot '../unity/WaterOilReset.cs')
    (Join-Path $PSScriptRoot '../unity/Editor/WaterOilStage.cs')
    (Join-Path $ArtifactDirectory 'binding.cs')
)
$assemblies = @(
    (Join-Path $unity 'UnityEngine.CoreModule.dll')
    (Join-Path $unity 'UnityEngine.PhysicsModule.dll')
    (Join-Path $unity 'UnityEditor.CoreModule.dll')
    (Join-Path $scriptAssemblies 'UdonSharp.Runtime.dll')
    (Join-Path $scriptAssemblies 'UdonSharp.Editor.dll')
    (Join-Path $scriptAssemblies 'VRC.SDKBase.dll')
    (Join-Path $scriptAssemblies 'VRC.SDK3.dll')
    (Join-Path $scriptAssemblies 'VRC.Udon.dll')
    (Join-Path $scriptAssemblies 'VRC.Udon.Serialization.OdinSerializer.dll')
    (Join-Path $basePlugins 'VRCSDKBase.dll')
    (Join-Path $worldsPlugins 'VRCSDK3.dll')
    (Join-Path $udonPlugins 'VRC.Udon.Common.dll')
)

function XmlPath($Path) {
    [System.Security.SecurityElement]::Escape((Resolve-Path -LiteralPath $Path).Path)
}

$items = @(
    foreach ($source in $sources) {
        '<Compile Include="{0}" />' -f (XmlPath $source)
    }
    foreach ($assembly in $assemblies) {
        '<Reference Include="{0}" />' -f (XmlPath $assembly)
    }
) -join [Environment]::NewLine
$null = New-Item -Force -ItemType Directory -Path $OutputDirectory
$checkProject = Join-Path $OutputDirectory 'WaterOilDriverCheck.csproj'
@"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net8.0</TargetFramework>
    <EnableDefaultCompileItems>false</EnableDefaultCompileItems>
    <NoWarn>CS0169;CS0649</NoWarn>
  </PropertyGroup>
  <ItemGroup>
$items
  </ItemGroup>
</Project>
"@ | Set-Content -LiteralPath $checkProject -Encoding UTF8
& dotnet build $checkProject --nologo
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
