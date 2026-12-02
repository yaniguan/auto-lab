"""Auto-Lab: protocol structuring, rehearsal, scheduling, hardware control and decision support
for autonomous wet laboratories, in one package.

Layers (each importable on its own):

- ``autolab.protocol``   parse and structure natural-language protocols, density/cleaning
- ``autolab.rehearsal``  digital-twin rehearsal, default-deny gates, error twins
- ``autolab.schedule``   DAG interleaving, time padding, co-execution, CP-SAT/LNS solvers
- ``autolab.hardware``   Opentrons compiler/codegen, HAL, motion, acoustic and edge runtime
- ``autolab.decision``   experiment design, epistemic probes, sourcing and attribution
- ``autolab.core``       shared labware/pipette catalog used by every layer
"""

__version__ = "0.2.0"
