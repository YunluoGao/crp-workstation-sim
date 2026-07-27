#!/usr/bin/env bash
# Write ASCII home-pose overlay + scene entry USD (J2=90° defaults).
# Args: <package_dir> <side:left|right> <entry_usd_path>
set -euo pipefail

PKG="$1"
SIDE="$2"
ENTRY="$3"
STEM="$(basename "$PKG")"
HOME_USDA="${PKG}/configuration/${STEM}_home_pose.usda"

mkdir -p "${PKG}/configuration"

cat > "${HOME_USDA}" <<'EOF'
#usda 1.0
(
    """CRP / dataset home defaults (degrees). J2=90° upright."""
)

over "RC09_05_urdf_SLDASM"
{
    over "joints"
    {
        over "J1_Joint"
        {
            float state:angular:physics:position = 0
            float state:angular:physics:velocity = 0
            float drive:angular:physics:targetPosition = 0
            float drive:angular:physics:targetVelocity = 0
        }
        over "J2_Joint"
        {
            float state:angular:physics:position = 90
            float state:angular:physics:velocity = 0
            float drive:angular:physics:targetPosition = 90
            float drive:angular:physics:targetVelocity = 0
        }
        over "J3_joint"
        {
            float state:angular:physics:position = 0
            float state:angular:physics:velocity = 0
            float drive:angular:physics:targetPosition = 0
            float drive:angular:physics:targetVelocity = 0
        }
        over "J4_Joint"
        {
            float state:angular:physics:position = 0
            float state:angular:physics:velocity = 0
            float drive:angular:physics:targetPosition = 0
            float drive:angular:physics:targetVelocity = 0
        }
        over "J5_Joint"
        {
            float state:angular:physics:position = 0
            float state:angular:physics:velocity = 0
            float drive:angular:physics:targetPosition = 0
            float drive:angular:physics:targetVelocity = 0
        }
        over "J6_Joint"
        {
            float state:angular:physics:position = 0
            float state:angular:physics:velocity = 0
            float drive:angular:physics:targetPosition = 0
            float drive:angular:physics:targetVelocity = 0
        }
        over "hand_narrow1_joint"
        {
            float state:angular:physics:position = 0
            float state:angular:physics:velocity = 0
            float drive:angular:physics:targetPosition = 0
            float drive:angular:physics:targetVelocity = 0
        }
    }
}
EOF

cat > "${ENTRY}" <<EOF
#usda 1.0
(
    """Scene entry: CRP home (J2=90°) over converted ${SIDE} arm package."""
    defaultPrim = "RC09_05_urdf_SLDASM"
    metersPerUnit = 1
    upAxis = "Z"
    subLayers = [
        @./${STEM}/configuration/${STEM}_home_pose.usda@,
        @./${STEM}/${STEM}.usd@,
    ]
)
EOF

echo "[home-pose] wrote ${HOME_USDA}"
echo "[home-pose] wrote ${ENTRY}"
