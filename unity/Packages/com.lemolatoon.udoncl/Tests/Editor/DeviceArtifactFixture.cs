using System;
using System.IO;
using NUnit.Framework;
using UnityEditor.PackageManager;

namespace Lemolatoon.Udoncl.Editor.Tests
{
    internal static class DeviceArtifactFixture
    {
        internal static string Bundle(string generator, string artifact)
        {
            string root = Environment.GetEnvironmentVariable("UDONCL_DEVICE_FIXTURE_ROOT");
            if (string.IsNullOrEmpty(root))
            {
                PackageInfo package = PackageInfo.FindForAssembly(
                    typeof(DeviceArtifactFixture).Assembly
                );
                Assert.NotNull(package, "Could not resolve the UdonCL package root.");
                root = Path.GetFullPath(
                    Path.Combine(package.resolvedPath, "..", "..", "..", "build")
                );
            }
            return Path.Combine(root, generator, artifact);
        }
    }
}
