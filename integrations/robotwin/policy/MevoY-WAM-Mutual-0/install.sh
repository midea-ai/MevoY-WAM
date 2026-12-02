#!/usr/bin/env bash
set -euo pipefail

release_root=${1:?Provide the MevoY-WAM release checkout}
xpl_root=${2:?Provide the RoboTwin XPolicyLab checkout}
python -m pip install --no-deps 'git+https://github.com/OpenWAM-Official/OpenWAM.git@d8dd33d8576b475f5a5cdc6fb8ca902778a199b3'
python -m pip install -c "${release_root}/integrations/robotwin/requirements-robotwin.txt" "${release_root}" "${xpl_root}"
