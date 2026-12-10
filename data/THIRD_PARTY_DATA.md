# Third-party data and model provenance

This repository's MIT license applies to PolySplat code only.  Every
downloaded dataset or pretrained model remains governed by its
publisher's terms.  The constructor stores each artifact locally and
does not upload, bundle, or relicense it.

| bucket | source used by the constructor | acquisition | redistribution note |
|---|---|---|---|
| canonical 13 | GraphDeco-INRIA official pretrained `models.zip` | automatic | use under upstream notices |
| LLFF | official LLFF archive through a pinned NerfBaselines recipe | automatic | retain upstream terms |
| Nerfstudio | official/community-hosted Nerfstudio captures through the pinned recipe | automatic | scene-specific terms may apply |
| SeaThru-NeRF | publisher's public archive through the pinned recipe | automatic | research-dataset terms apply |
| Zip-NeRF | Google Research public undistorted archives | automatic | retain upstream notices |
| Eyeful Tower | Meta's public S3 bucket | automatic | upstream repository is MIT; data notices still apply |
| Mill 19 | CMU Mega-NeRF public archives | automatic | follow Mega-NeRF/Mill 19 terms |
| H3DGS SmallCity and Campus | GraphDeco-INRIA official scene and hierarchy releases | automatic | use under upstream notices; review the publisher's GDPR notice for Campus |
| Tanks and Temples | upstream terms plus a frozen community COLMAP conversion | explicit opt-in | do not redistribute without permission |
| DL3DV | user download after accepting DL3DV terms | manual | do not automate or bypass access terms |
| UrbanScene3D Residence | user data plus Mega-NeRF refined poses | manual | follow both upstream licenses |
| WorldEngine navigation scenes | official OpenDriveLab WorldEngine `navtest/assets/part001.tar.gz` | explicit opt-in, selectively streamed | CC-BY-NC-SA-4.0; attribution/share-alike required and commercial use restricted |

Primary upstream locations are recorded in
[`manifests/benchmark-76-v1.json`](manifests/benchmark-76-v1.json), not
duplicated as opaque binary files.  The software lock records the exact
revision of any helper whose download recipe is part of the benchmark.

Before using the data commercially, obtain legal review of every
applicable dataset and model license.  A successful download is not
evidence of commercial-use or redistribution permission.

The constructor does not redistribute either source.  For WorldEngine
it reads only the three required directories from the publisher-hosted,
commit-pinned archive and stops the HTTP stream after the third
directory.  The static benchmark source PLY is derived from the
checkpoint's `background` and `skybox` components; dynamic
`rigid_object_*` components are intentionally excluded, matching the
original benchmark construction.
