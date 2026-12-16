# VPM release process

The public Unity package combines the contents of
`unity/Packages/com.lemolatoon.udoncl` with the SAXPY, ONNX MNIST and Water MD
example archives generated from the release commit.

## One-time GitHub configuration

1. Create the repository variable `PACKAGE_NAME` with the value
   `com.lemolatoon.udoncl`.
2. In **Settings → Pages → Build and deployment**, select **GitHub Actions** as
   the source.
3. Keep the default Actions `GITHUB_TOKEN` enabled. No Unity license or custom
   repository secret is required for packaging or listing publication.

The listing is published at
`https://lemolatoon.github.io/udoncl/index.json`.

## Validate locally

Check the package source with the dependency-free structural validator:

```text
python scripts/validate_vpm_package.py --source
```

To generate the importable examples locally, build the compiler with the
usual `udoncl` preset, then run:

```text
ctest --test-dir build/udoncl --output-on-failure -R "^vpm-package$"
python scripts/validate_vpm_package.py build/udoncl/tests/vpm-package/com.lemolatoon.udoncl
```

Use the generated directory for a local Unity Package Manager installation
with examples. When the VPM CLI is installed, use the same path:

```text
vpm check package build/udoncl/tests/vpm-package/com.lemolatoon.udoncl
vpm add package build/udoncl/tests/vpm-package/com.lemolatoon.udoncl -p path/to/WorldProject
```

The example ZIPs live under the build directory. The background commit
validation service checks the package source and tests Unity with a generated
package from the same commit.

## Publish a version

1. Update `version` in the package `package.json` using SemVer.
2. Add the same version to `CHANGELOG.md` and replace `Unreleased` with the
   release date.
3. Run the repository precommit gate and commit the release metadata.
4. Push the commit.
5. Run **Build VPM Release** from the GitHub Actions tab.

The release workflow builds the package examples, validates the assembled
package, and publishes a ZIP whose root contains `package.json` alongside the
standalone manifest. A suffix such as `-beta.1` marks a prerelease.

Publishing or changing a GitHub Release triggers **Build VPM Listing**, which
uses VRChat's official listing builder and deploys `Website` to GitHub Pages.

Published versions and their release archives are immutable. Do not delete an
old release or reuse its version, because existing VPM projects may depend on
that exact archive.
