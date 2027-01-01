"""Three-Plane architecture: Proposal, Governance, and Actuation planes.

- ``autolab.planes.contracts``  typed wire contracts (standard library only)
- ``autolab.planes.proposal``   proposer-facing channel and sandboxed proposer runner
- ``autolab.planes.governance`` deterministic gates, fail-closed evaluation, envelope minting
- ``autolab.planes.actuation``  the only plane that holds a HAL controller
- ``autolab.planes.runtime``    trusted wiring of the three planes

This package initializer intentionally imports nothing, so loading a Proposal
Plane module never pulls Governance or Actuation code into the proposer process.
See ``docs/three_plane_architecture.md``.
"""
