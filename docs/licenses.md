# Licenses

The parts of a released model have their licenses: the models and the documentation [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the source code which creates and simulates them [MIT](https://opensource.org/license/MIT), and the data of a model package may have one of their own, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) or CC BY-SA 4.0, which its release names (`ReleaseSettings.data_license`, see [Release](release.md#the-release-metadata-of-a-project)). `sbmlsim.licenses` holds the texts as resources of sbmlsim and writes them into a directory:

| File | License | Where the text comes from | Where it goes |
|---|---|---|---|
| `cc-by-sa-4.0.txt` | CC BY-SA 4.0, the models and the documentation | the plain text legal code of creativecommons.org, byte for byte, also the file of the models of pkdb_models | the [COMBINE archive](https://combinearchive.org) of the model, the `.omex` file which packs the SBML, the documentation and the figures into one file, and the release repository |
| `mit.txt` | MIT, the source code | the MIT text of the models of pkdb_models, byte for byte, with the copyright of the model | the COMBINE archive and the release repository |
| `cc-by-4.0.txt` | CC BY 4.0, the data of a package whose release states it | the plain text legal code of creativecommons.org, byte for byte | the release repository only, written by its build; the archive holds no data |

The texts of the Creative Commons licenses are the same for every model. The text of MIT starts with the copyright, which names the years and the authors of the model, e.g. `Copyright (c) 2024-2025 Matthias König`; it is the only part in which the MIT texts of two models differ, so it is the argument `copyright` of the functions, without the words `Copyright (c)`, which the text adds.

## Usage

```python
import tempfile
from pathlib import Path

from sbmlsim.licenses import License, license_text, write_license

results = Path(tempfile.mkdtemp())
cc_by_sa = write_license(results, License.CC_BY_SA_4_0)
cc_by = write_license(results, License.CC_BY_4_0)
mit = write_license(results, License.MIT, copyright="2026 Matthias König")
print(cc_by_sa.name, cc_by.name, mit.name)
print(mit.read_text(encoding="utf-8").splitlines()[0])
print(license_text(License.CC_BY_SA_4_0).splitlines()[0])
print(license_text(License.CC_BY_4_0).splitlines()[0])
print(License.CC_BY_4_0.label, License.CC_BY_4_0.url)
```

```text title="Output"
cc-by-sa-4.0.txt cc-by-4.0.txt mit.txt
Copyright (c) 2026 Matthias König
Attribution-ShareAlike 4.0 International
Attribution 4.0 International
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
```

The files are named after the license, `cc-by-sa-4.0.txt`, `cc-by-4.0.txt` and `mit.txt`, and are written in UTF-8 with line feeds as line endings on every platform, so a model creates the same files byte for byte on Linux, macOS and Windows. A license is given as a `License` or as its value (`"mit"`), and has its short name (`label`) and the URL of its legal code (`url`), which the badges and the license lines of a release show; MIT without a copyright, a Creative Commons license with one, and a copyright which is empty, spans several lines or starts with `Copyright` are errors.

## The COMBINE archive of a model

The factory of a model writes the texts next to its models and adds them to the entries of the archive. `sbmlsim.release.archive.write_archive(models, out, name=..., copyright=...)` does both: it writes the flat model of a model with submodels, the differential equations of every flat model as markdown and its antimony, the license texts and `<name>.omex` with the README, the licenses, the models and further models and files as entries (the first model, flat, is the master); it returns the files with their entries by the keys of a factory (`README`, `cc-by`, `mit`, the stem of every model), see the [API](api/release.archive.md). A factory which builds its archive itself adds the licenses with [pymetadata](https://github.com/matthiaskoenig/pymetadata):

```py
from pymetadata.omex import EntryFormat, ManifestEntry
from sbmlsim.licenses import License, write_license

entries = {
    license.value: {
        "path": write_license(results_dir, license, copyright=copyright),
        "entry": ManifestEntry(
            location=f"./{license.filename}", format=EntryFormat.TXT, master=False
        ),
    }
    for license, copyright in [
        (License.CC_BY_SA_4_0, None),
        (License.MIT, "2024-2025 Matthias König"),
    ]
}
```

The [release](release.md) of a project writes the archive named by `ReleaseSettings.archive` and attaches it to the GitHub release.
