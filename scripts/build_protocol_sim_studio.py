"""Build the Step-Authentic, Analytical-IK WebGL2 GGX-PBR 3D Sim-to-Real Studio for All 55 Protocols.

Generates `docs/sim_studio/index.html` and `site/sim/index.html` embedding:
  1. All 55 Auto-Lab protocols across 7 families (raw + TwinJEPA-repaired canonical steps & N=32 MC UQ).
  2. In-browser real-time first-principles coupled multi-physics solver (Hagen-Poiseuille conical nozzle
     air-cushion shift, viscous tip-film retention, Peclet jet homogenization, A-stable exponential
     sample thermal lag, Fickian-Antoine evaporation, Arrhenius/van 't Hoff denaturation, Beer-Lambert/
     Hill/qPCR/Mie readouts, symplectic Bessel (1,1) slosh, and deterministic Python rule audit).
  3. Exact 3D well-coordinate gantry trajectories, continuous single-plate world pose tracking,
     distance-locked 14-DoF Microduck bipedal walking kinematics, and closed-form 6-DoF Dual-UR5e
     inverse kinematics (`solveUR5eIK`) with motorized incubator door, centrifuge lid/rotor, 8-ch washer
     manifold, and sliding plate-reader laser drawer.
  4. Side-by-side synchronized Protocol Step Execution Script + Interactive Counterfactual Workbench
     (extend duration, swap instrument, swap reagent, modify volume/temp/mix/seal/RH/mu conditions,
     and swap plate & pipette tip materials with instant live re-simulation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autolab.virtual_world.protocol_multiphysics_sim import simulate_all_protocols_catalog  # noqa: E402
from autolab.world_model.sim2real_bridge import build_studio_world_model_calibration  # noqa: E402
from autolab.world_model.molecule_structures import build_molecule_registry  # noqa: E402

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Auto-Lab Sim-to-Real Studio</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    html, body {
      margin: 0; padding: 0;
      background: #f8fafc;
      color: #0f172a;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 13px;
      -webkit-font-smoothing: antialiased;
    }
    .mono { font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #f1f5f9; }
    ::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: #94a3b8; }
    .card {
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .pill-btn {
      padding: 4px 10px;
      border-radius: 7px;
      font-size: 11.5px;
      font-weight: 500;
      border: 1px solid #e2e8f0;
      background: #ffffff;
      color: #475569;
      cursor: pointer;
      transition: all 0.12s ease;
      white-space: nowrap;
    }
    .pill-btn:hover { color: #0f172a; border-color: #cbd5e1; background: #f8fafc; }
    .pill-btn.active {
      background: #0f172a;
      border-color: #0f172a;
      color: #ffffff;
    }
    .tab-btn {
      padding: 7px 12px;
      border-radius: 8px;
      font-size: 12px;
      font-weight: 500;
      color: #64748b;
      background: transparent;
      border: 1px solid transparent;
      cursor: pointer;
      transition: all 0.12s ease;
      white-space: nowrap;
    }
    .tab-btn:hover { color: #0f172a; background: #f1f5f9; }
    .tab-btn.active {
      color: #0f172a;
      background: #ffffff;
      border-color: #e2e8f0;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    .step-row {
      border-left: 3px solid transparent;
      transition: background 0.12s, border-color 0.12s;
    }
    .step-row:hover { background: #f8fafc; }
    .step-row.running {
      background: #f0f9ff;
      border-left-color: #0284c7;
    }
    .step-row.selected-edit {
      background: #eff6ff;
      border-left-color: #2563eb;
    }
    .ctrl-input {
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 7px;
      color: #0f172a;
      padding: 5px 8px;
      font-size: 12px;
      transition: border-color 0.12s, box-shadow 0.12s;
    }
    .ctrl-input:focus {
      outline: none;
      border-color: #0284c7;
      box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.12);
    }
    .field-lbl {
      display: block;
      font-size: 11px;
      font-weight: 500;
      color: #64748b;
      margin-bottom: 3px;
    }
    input[type="range"] { accent-color: #0284c7; }
    canvas#glCanvas { display: block; width: 100%; height: 100%; cursor: grab; }
    canvas#glCanvas:active { cursor: grabbing; }
    details summary::-webkit-details-marker { display: none; }
    .mol-3d-canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
    .mol-3d-canvas:active { cursor: grabbing; }
    .mol-card-highlight { box-shadow: 0 0 0 2px #0284c7, 0 4px 12px rgba(2, 132, 199, 0.14); }
  </style>
</head>
<body class="min-h-screen flex flex-col">

  <!-- Minimal Clean Header -->
  <header class="h-14 px-5 flex items-center justify-between gap-4 border-b border-slate-200 bg-white sticky top-0 z-30">
    <div class="flex items-center gap-3 min-w-0">
      <a href="https://yaniguan.github.io/auto-lab/" target="_top" title="Auto-Lab Home"
         class="w-7 h-7 rounded-lg bg-slate-900 flex items-center justify-center font-semibold text-white text-xs shrink-0 no-underline">AL</a>
      <span class="font-semibold text-slate-900 tracking-tight text-sm whitespace-nowrap">Auto-Lab Studio</span>
      <span class="hidden md:inline text-slate-300">/</span>
      <div class="flex items-center gap-2 min-w-0">
        <select id="famSelect" class="ctrl-input text-xs py-1 max-w-[130px] hidden sm:block" title="Filter protocol family">
          <option value="all">All (55)</option>
          <option value="biochem_twins">Assays (24)</option>
          <option value="opentrons_liquid">OT-Flex (9)</option>
          <option value="workcell_campaigns">Workcell (11)</option>
          <option value="fault_rehearsal">Faults (6)</option>
          <option value="protein_bioprocess">Protein (2)</option>
          <option value="chem_sdl_xdl">Chem XDL (2)</option>
          <option value="embodied_sim2real">Embodied (1)</option>
        </select>
        <input id="searchBox" type="text" placeholder="Search 55 protocols..." class="ctrl-input py-1 w-36 hidden xl:block" />
        <select id="protoSelect" class="ctrl-input py-1 max-w-[300px] sm:max-w-[360px] font-medium truncate"></select>
        <span id="protoCount" class="hidden">55</span>
      </div>
    </div>

    <div class="flex items-center gap-2 shrink-0">
      <button id="btnRunRollout" class="px-3.5 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-700 text-white text-xs font-semibold cursor-pointer shadow-sm transition-colors">
        Run Rollout
      </button>
      <button id="btnOpenTable" class="pill-btn">All 55</button>
      <button id="btnExportUsd" class="pill-btn hidden sm:inline-block">Export .usda</button>
    </div>
  </header>

  <!-- Spacious 2-Column Workspace -->
  <div class="flex-1 w-full max-w-[1560px] mx-auto grid grid-cols-12 gap-5 p-5 items-start">

    <!-- LEFT COLUMN: Protocol Steps & Full Detail Editor -->
    <aside class="col-span-12 lg:col-span-5 flex flex-col gap-4">

      <div class="card overflow-hidden flex flex-col">
        <!-- Protocol Editor Header -->
        <div class="px-4 py-3 border-b border-slate-200 flex items-center justify-between gap-2 bg-slate-50/70">
          <div class="min-w-0">
            <div class="flex items-center gap-2">
              <h2 class="text-xs font-semibold text-slate-900 uppercase tracking-wider">Protocol Editor</h2>
              <span id="modifiedBadge" class="hidden px-1.5 py-0.5 rounded text-[10px] font-medium bg-amber-100 text-amber-800 mono">Edited</span>
            </div>
            <div id="stepQueueMeta" class="text-[11px] text-slate-500 mono mt-0.5">Step 1/11 · 70.9m total</div>
          </div>
          <div class="flex items-center gap-1.5 shrink-0">
            <button id="btnAddStep" class="pill-btn">+ Step</button>
            <button id="btnToggleJson" class="pill-btn">Raw JSON</button>
            <button id="btnResetProto" class="pill-btn">Reset</button>
          </div>
        </div>

        <!-- Visual Mode: Step Queue + Full Step Inspector -->
        <div id="visualEditorPane" class="flex flex-col">
          <div id="stepScriptList" class="max-h-[265px] overflow-y-auto divide-y divide-slate-100 border-b border-slate-200"></div>

          <!-- Full Step Detail Inspector -->
          <div class="p-4 space-y-3 bg-white">
            <div class="flex items-center justify-between gap-2">
              <span id="editHeaderLbl" class="text-xs font-semibold text-slate-900 truncate">Step #01 Details</span>
              <label class="flex items-center gap-1.5 text-[11px] text-slate-500 cursor-pointer shrink-0">
                <input id="chkFollowActive" type="checkbox" class="accent-sky-600" />
                <span>Follow playback</span>
              </label>
            </div>

            <div class="grid grid-cols-12 gap-2.5">
              <div class="col-span-6">
                <label class="field-lbl" for="selStepOp">Operation</label>
                <select id="selStepOp" class="w-full ctrl-input">
                  <option value="transfer">transfer</option>
                  <option value="aspirate">aspirate</option>
                  <option value="dispense">dispense</option>
                  <option value="mix">mix</option>
                  <option value="incubate">incubate</option>
                  <option value="heat">heat</option>
                  <option value="cool">cool</option>
                  <option value="thermocycle">thermocycle</option>
                  <option value="spin">spin</option>
                  <option value="wash">wash</option>
                  <option value="magnetic_engage">magnetic_engage</option>
                  <option value="measure">measure</option>
                  <option value="pick_up_tip">pick_up_tip</option>
                  <option value="drop_tip">drop_tip</option>
                  <option value="move_plate">move_plate</option>
                  <option value="seal">seal</option>
                  <option value="unseal">unseal</option>
                </select>
              </div>
              <div class="col-span-6">
                <label class="field-lbl" for="selStepInst">Instrument</label>
                <select id="selStepInst" class="w-full ctrl-input">
                  <option value="liquid_handler">OT-Flex P300</option>
                  <option value="liquid_handler_p20">OT-Flex P20 (&lt;20 µL)</option>
                  <option value="positive_displacement">Positive-Displacement</option>
                  <option value="thermocycler">On-Deck Thermocycler</option>
                  <option value="heater_shaker">Heater-Shaker</option>
                  <option value="mag_deck">Magnetic Deck</option>
                  <option value="incubator">Convection Incubator</option>
                  <option value="centrifuge">Centrifuge</option>
                  <option value="plate_washer">Plate Washer</option>
                  <option value="plate_reader">Plate Reader</option>
                  <option value="microduck">Microduck Carrier</option>
                </select>
              </div>

              <div class="col-span-6">
                <label class="field-lbl" for="inpStepSource">Source Well / Slot</label>
                <input id="inpStepSource" type="text" value="res:1" class="w-full ctrl-input mono" />
              </div>
              <div class="col-span-6">
                <label class="field-lbl" for="inpStepDest">Destination Well / Slot</label>
                <input id="inpStepDest" type="text" value="B01" class="w-full ctrl-input mono" />
              </div>

              <div class="col-span-4">
                <label class="field-lbl" for="inpStepVol">Volume (µL)</label>
                <input id="inpStepVol" type="number" min="0" max="2000" step="1" value="50" class="w-full ctrl-input mono" />
              </div>
              <div class="col-span-4">
                <label class="field-lbl" for="inpStepConc">Conc. Scale (×)</label>
                <input id="inpStepConc" type="number" min="0.05" max="20" step="0.1" value="1.0" class="w-full ctrl-input mono" />
              </div>
              <div class="col-span-4">
                <label class="field-lbl" for="inpStepTemp">Temp (°C)</label>
                <input id="inpStepTemp" type="number" min="2" max="105" step="0.5" value="25" class="w-full ctrl-input mono" />
              </div>

              <div class="col-span-7">
                <div class="flex items-center justify-between mb-0.5">
                  <label class="field-lbl !mb-0" for="inpStepDur">Duration (s)</label>
                  <div class="flex gap-1">
                    <button data-durmult="0.5" class="dur-btn px-1.5 py-0.2 rounded bg-slate-100 hover:bg-slate-200 text-[10px] text-slate-700 cursor-pointer">×0.5</button>
                    <button data-durmult="2" class="dur-btn px-1.5 py-0.2 rounded bg-slate-100 hover:bg-slate-200 text-[10px] text-slate-700 cursor-pointer">×2</button>
                    <button data-duradd="600" class="dur-btn px-1.5 py-0.2 rounded bg-slate-100 hover:bg-slate-200 text-[10px] text-slate-700 cursor-pointer">+10m</button>
                  </div>
                </div>
                <div class="flex items-center gap-2">
                  <input id="inpStepDur" type="number" min="0.5" max="172800" step="0.5" value="4.0" class="w-24 ctrl-input mono" />
                  <span id="lblStepDurHuman" class="text-[11px] text-slate-500 mono truncate">4.0s</span>
                </div>
              </div>
              <div class="col-span-5">
                <label class="field-lbl" for="inpStepMix">Mix Cycles</label>
                <input id="inpStepMix" type="number" min="0" max="30" step="1" value="0" class="w-full ctrl-input mono" />
              </div>

              <div class="col-span-4">
                <label class="field-lbl" for="inpStepRpm">Speed (RPM/RCF)</label>
                <input id="inpStepRpm" type="number" min="0" max="15000" step="50" value="0" class="w-full ctrl-input mono" />
              </div>
              <div class="col-span-4">
                <label class="field-lbl" for="inpStepWl">Wavelength (nm)</label>
                <input id="inpStepWl" type="number" min="200" max="900" step="5" value="450" class="w-full ctrl-input mono" />
              </div>
              <div class="col-span-4">
                <label class="field-lbl" for="selStepPipette">Pipette</label>
                <select id="selStepPipette" class="w-full ctrl-input">
                  <option value="p300_single_gen2">P300 Gen2</option>
                  <option value="p20_single_gen2">P20 Gen2</option>
                  <option value="p1000_single_gen2">P1000 Gen2</option>
                  <option value="positive_displacement">Pos-Disp</option>
                </select>
              </div>

              <div class="col-span-12 flex flex-wrap items-center justify-between gap-2 pt-1">
                <div class="flex items-center gap-4">
                  <label class="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                    <input id="chkStepNewTip" type="checkbox" checked class="accent-sky-600" />
                    <span>Fresh Tip</span>
                  </label>
                  <label class="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                    <input id="chkStepSealed" type="checkbox" class="accent-sky-600" />
                    <span>Plate Sealed</span>
                  </label>
                </div>
                <input id="inpStepNote" type="text" placeholder="Optional step note..." class="ctrl-input text-xs flex-1 min-w-[140px]" />
              </div>
            </div>
          </div>
        </div>

        <!-- Raw JSON Mode (Full Protocol Power-User Editor) -->
        <div id="rawJsonPane" class="hidden p-4 space-y-2.5 bg-white">
          <div class="flex items-center justify-between">
            <span class="text-xs font-medium text-slate-700">Edit full protocol JSON (global parameters &amp; steps)</span>
            <button id="btnApplyJson" class="px-3 py-1 rounded-lg bg-sky-600 hover:bg-sky-700 text-white text-xs font-semibold cursor-pointer">Apply &amp; Rollout</button>
          </div>
          <textarea id="txtRawJson" rows="18" spellcheck="false" class="w-full ctrl-input mono text-[11px] leading-relaxed bg-slate-50"></textarea>
          <div id="jsonErrBanner" class="hidden text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2 mono"></div>
        </div>
      </div>

      <!-- Active Protocol Molecules Quick-Access 2D Strip -->
      <div class="card p-3 bg-white space-y-2">
        <div class="flex items-center justify-between gap-2">
          <div class="flex items-center gap-1.5">
            <span class="text-xs font-semibold text-slate-800 uppercase tracking-wider">Protocol Molecules</span>
            <span id="leftMolCount" class="px-1.5 py-0.5 rounded-full bg-sky-50 text-sky-700 border border-sky-200/80 text-[10px] mono font-medium">0</span>
          </div>
          <button id="btnOpenMoleculesTab" class="text-[11px] font-medium text-sky-700 hover:text-sky-900 cursor-pointer bg-transparent border-0">
            2D &amp; 3D Gallery &rarr;
          </button>
        </div>
        <div id="leftMolChips" class="flex flex-wrap gap-1.5"></div>
      </div>

      <!-- Collapsible Environment, Materials & Safety Disclosure -->
      <details class="card overflow-hidden">
        <summary class="px-4 py-3 flex items-center justify-between cursor-pointer select-none bg-white hover:bg-slate-50 transition-colors">
          <span class="text-xs font-semibold text-slate-800 uppercase tracking-wider">Environment, Materials &amp; Safety</span>
          <span class="text-[11px] text-slate-400">Expand</span>
        </summary>
        <div class="p-4 pt-2 border-t border-slate-100 space-y-3 bg-white">
          <div class="grid grid-cols-12 gap-2.5">
            <div class="col-span-6">
              <label class="field-lbl" for="selReagent">Reagent / Liquid Class</label>
              <select id="selReagent" class="w-full ctrl-input">
                <option value="aqueous_pbs">Aqueous PBS Buffer</option>
                <option value="glycerol_50_mastermix">50% Glycerol Mastermix (Viscous)</option>
                <option value="ethanol_80_wash">80% Ethanol Wash (Volatile)</option>
                <option value="dmso_100_stock">100% DMSO Stock</option>
                <option value="thermolabile_cas9_igg">Thermolabile Cas9 / IgG</option>
                <option value="thermostable_taq_kod">Thermostable Taq / KOD</option>
              </select>
            </div>
            <div class="col-span-6">
              <label class="field-lbl" for="selPlateFmt">Plate Format</label>
              <select id="selPlateFmt" class="w-full ctrl-input">
                <option value="96">96-Well Standard</option>
                <option value="384">384-Well High-Density</option>
              </select>
            </div>
            <div class="col-span-6">
              <label class="field-lbl" for="selPlateMat">Microplate Material</label>
              <select id="selPlateMat" class="w-full ctrl-input">
                <option value="pp_standard">Polypropylene (PP)</option>
                <option value="ps_high_bind">Polystyrene (PS Optical)</option>
                <option value="lobind_fluoropolymer">LoBind Fluoropolymer</option>
                <option value="quartz_uv_coc">Quartz / UV-COC</option>
                <option value="ptfe_borosilicate">PTFE / Borosilicate</option>
              </select>
            </div>
            <div class="col-span-6">
              <label class="field-lbl" for="selTipMat">Pipette Tip Surface</label>
              <select id="selTipMat" class="w-full ctrl-input">
                <option value="virgin_pp_tip">Virgin PP Tip</option>
                <option value="low_retention_ptfe_tip">Low-Retention PTFE</option>
                <option value="conductive_carbon_lls_tip">Conductive Carbon LLS</option>
              </select>
            </div>
          </div>

          <div class="grid grid-cols-3 gap-3 pt-1">
            <label class="space-y-1">
              <div class="flex justify-between text-[11px] text-slate-600"><span>Ambient RH</span><span id="lblRh" class="mono font-medium">72%</span></div>
              <input id="sldRh" type="range" min="20" max="90" step="1" value="72" class="w-full" />
            </label>
            <label class="space-y-1">
              <div class="flex justify-between text-[11px] text-slate-600"><span>Wet-Floor μ</span><span id="lblMu" class="mono font-medium">0.24</span></div>
              <input id="sldMu" type="range" min="0.12" max="0.85" step="0.02" value="0.24" class="w-full" />
            </label>
            <label class="space-y-1">
              <div class="flex justify-between text-[11px] text-slate-600"><span>Sim2Real Gap</span><span id="lblGapScale" class="mono font-medium">1.0×</span></div>
              <input id="sldGapScale" type="range" min="0.2" max="2.5" step="0.1" value="1.0" class="w-full" />
            </label>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-100">
            <div class="flex items-center gap-4">
              <label class="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                <input id="chkZvdShield" type="checkbox" checked class="accent-sky-600" />
                <span>ZVD Slosh Shield</span>
              </label>
              <label class="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                <input id="chkTwinRepair" type="checkbox" checked class="accent-emerald-600" />
                <span>Auto Fault Repair</span>
              </label>
            </div>
            <div class="flex items-center gap-2">
              <button id="btnAutoFix" class="pill-btn !text-emerald-700 !border-emerald-200 !bg-emerald-50">Repair Faults</button>
              <button id="btnEstop" class="pill-btn !text-rose-700 !border-rose-200 !bg-rose-50">E-STOP</button>
            </div>
          </div>
        </div>
      </details>
    </aside>

    <!-- RIGHT COLUMN: Clean 3D Stage + Tabbed Rollout Results -->
    <main class="col-span-12 lg:col-span-7 flex flex-col gap-4">

      <!-- Clean 3D Digital Twin Stage (Zero Cockpit Clutter) -->
      <div class="card overflow-hidden">
        <div class="relative bg-[#0c1220]" style="height: 368px;">
          <canvas id="glCanvas"></canvas>
          <!-- Single subtle camera preset pill in top-right -->
          <div class="absolute top-3 right-3 z-10 flex items-center gap-1 p-1 rounded-lg bg-slate-900/75 backdrop-blur-md border border-white/10">
            <button data-cam="auto" class="cam-btn px-2 py-0.5 rounded text-[11px] font-medium bg-white/15 text-white cursor-pointer">Auto</button>
            <button data-cam="deck" class="cam-btn px-2 py-0.5 rounded text-[11px] font-medium text-slate-300 hover:text-white cursor-pointer">Deck</button>
            <button data-cam="duck" class="cam-btn px-2 py-0.5 rounded text-[11px] font-medium text-slate-300 hover:text-white cursor-pointer">Carrier</button>
            <button data-cam="chase" class="cam-btn px-2 py-0.5 rounded text-[11px] font-medium text-slate-300 hover:text-white cursor-pointer">Chase</button>
          </div>
        </div>

        <!-- Clean 1-Line Playback & Live Status Strip -->
        <div class="px-4 py-2.5 bg-white border-t border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div class="flex items-center gap-1.5">
            <button id="btnPlay" class="px-2.5 py-1 rounded-md bg-slate-900 hover:bg-slate-800 text-white text-xs font-medium cursor-pointer">Pause</button>
            <button id="btnPrevStep" class="pill-btn !px-2" title="Previous step">&lsaquo;</button>
            <button id="btnNextStep" class="pill-btn !px-2" title="Next step">&rsaquo;</button>
            <button id="btnRestart" class="pill-btn !px-2" title="Restart">&#8634;</button>
          </div>

          <input id="timeScrubber" type="range" min="0" max="1000" value="0" class="flex-1 min-w-[120px]" />

          <div class="flex items-center gap-1">
            <button data-spd="0.5" class="spd-btn pill-btn !px-2 !py-0.5">0.5×</button>
            <button data-spd="1" class="spd-btn pill-btn active !px-2 !py-0.5">1×</button>
            <button data-spd="2" class="spd-btn pill-btn !px-2 !py-0.5">2×</button>
          </div>
        </div>

        <!-- Single Quiet Live Status Line -->
        <div class="px-4 py-2 bg-slate-50 border-t border-slate-100 flex items-center justify-between gap-3 text-[11.5px] mono">
          <div class="flex items-center gap-2 min-w-0">
            <span id="vpStepNum" class="font-semibold text-sky-700 shrink-0">Step 1/11</span>
            <span class="text-slate-300">·</span>
            <span id="vpStepDesc" class="text-slate-700 truncate">transfer res:1 → B01 (50.0 µL)</span>
          </div>
          <div class="flex items-center gap-2.5 shrink-0">
            <span id="hudTemp" class="text-slate-600">25.0 °C</span>
            <span id="timeLabel" class="text-slate-400">0s</span>
            <span id="vpBadge" class="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">GO</span>
          </div>
        </div>
      </div>

      <!-- ONE Clean Rollout Results Card with 3 Simple Tabs -->
      <div class="card overflow-hidden">
        <div class="px-4 py-2.5 border-b border-slate-200 bg-slate-50/70 flex flex-wrap items-center justify-between gap-2">
          <div class="flex items-center gap-1 flex-wrap" role="tablist">
            <button data-tab="summary" class="tab-btn active">Summary &amp; Plate</button>
            <button data-tab="molecules" class="tab-btn">Molecules (2D &amp; 3D) <span id="molCountBadge" class="ml-1 px-1.5 py-0.5 rounded-full bg-sky-100 text-sky-700 text-[10px] mono">0</span></button>
            <button data-tab="trajectories" class="tab-btn">Trajectories (ODEs &amp; World Model)</button>
            <button data-tab="timeline" class="tab-btn">Timeline &amp; Verification</button>
            <button data-tab="history" class="tab-btn">History &amp; Log <span id="historyCountBadge" class="ml-1 px-1.5 py-0.5 rounded-full bg-slate-200/80 text-slate-600 text-[10px] mono">0</span></button>
          </div>
          <div class="flex items-center gap-2">
            <span id="ledgerSyncPill" class="text-[10.5px] mono px-2 py-0.5 rounded-full bg-slate-100 text-slate-500">Local log</span>
            <span id="rolloutDeltaPill" class="text-[11px] mono text-slate-500">Baseline rollout</span>
          </div>
        </div>

        <!-- TAB 1: Summary KPIs & Microplate State -->
        <div id="tab-summary" class="p-4 space-y-4">
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div class="p-3 rounded-lg bg-slate-50 border border-slate-200/80">
              <div class="text-[11px] text-slate-500 font-medium">Assay Z'</div>
              <div id="kpiZ" class="text-lg font-semibold text-emerald-700 mono mt-0.5">0.947</div>
              <div id="kpiZDelta" class="text-[10.5px] mono text-slate-400 mt-0.5">baseline</div>
            </div>
            <div class="p-3 rounded-lg bg-slate-50 border border-slate-200/80">
              <div class="text-[11px] text-slate-500 font-medium">Replicate %CV</div>
              <div id="kpiCv" class="text-lg font-semibold text-sky-700 mono mt-0.5">1.16%</div>
              <div id="kpiCvDelta" class="text-[10.5px] mono text-slate-400 mt-0.5">baseline</div>
            </div>
            <div class="p-3 rounded-lg bg-slate-50 border border-slate-200/80">
              <div class="text-[11px] text-slate-500 font-medium">Evap Loss</div>
              <div id="kpiEvap" class="text-lg font-semibold text-amber-700 mono mt-0.5">0.35%</div>
              <div id="kpiEvapDelta" class="text-[10.5px] mono text-slate-400 mt-0.5">baseline</div>
            </div>
            <div class="p-3 rounded-lg bg-slate-50 border border-slate-200/80">
              <div class="text-[11px] text-slate-500 font-medium">Sim-to-Real Gap</div>
              <div id="kpiBias" class="text-lg font-semibold text-violet-700 mono mt-0.5">1.8%</div>
              <div id="kpiBiasDelta" class="text-[10.5px] mono text-slate-400 mt-0.5">90% conformal</div>
            </div>
          </div>

          <div class="space-y-2">
            <div class="flex items-center justify-between gap-2 flex-wrap">
              <span class="text-xs font-semibold text-slate-800">Microplate State (<span id="plateFmtLbl">96-Well</span>)</span>
              <div class="flex gap-1">
                <button data-pmode="vol" class="pmode-btn pill-btn active !py-0.5">Volume</button>
                <button data-pmode="optical" class="pmode-btn pill-btn !py-0.5">Optical</button>
                <button data-pmode="conc" class="pmode-btn pill-btn !py-0.5">Conc</button>
                <button data-pmode="mix" class="pmode-btn pill-btn !py-0.5">Mixing</button>
              </div>
            </div>
            <canvas id="plateCanvas" width="640" height="176" class="w-full rounded-lg bg-slate-50 border border-slate-200 block cursor-crosshair"></canvas>
            <div id="wellHoverInfo" class="text-[11px] mono text-slate-500 flex items-center justify-between gap-2">
              <span class="truncate">Hover any well to inspect live volume, concentration, and mixing state</span>
              <span id="readoutUnitLbl" class="text-sky-700 shrink-0 whitespace-nowrap">RFU (530 nm)</span>
            </div>
          </div>
        </div>

        <!-- TAB 1B: Protocol Molecules (2D Images & Interactive 3D Structures) -->
        <div id="tab-molecules" class="hidden p-4 space-y-3.5">
          <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-100">
            <div class="flex items-center gap-2 flex-wrap">
              <span class="text-xs font-semibold text-slate-900">Chemical &amp; Biological Species</span>
              <span id="molGallerySummary" class="text-[11px] text-slate-500 mono">0 species</span>
            </div>
            <div class="flex items-center gap-2 flex-wrap">
              <div class="hidden sm:flex items-center gap-1.5 text-[10px] mono text-slate-500 mr-1">
                <span class="inline-flex items-center gap-1"><span class="w-2 h-2 rounded-full bg-slate-700 inline-block"></span>C</span>
                <span class="inline-flex items-center gap-1"><span class="w-2 h-2 rounded-full bg-blue-600 inline-block"></span>N</span>
                <span class="inline-flex items-center gap-1"><span class="w-2 h-2 rounded-full bg-red-600 inline-block"></span>O</span>
                <span class="inline-flex items-center gap-1"><span class="w-2 h-2 rounded-full bg-orange-500 inline-block"></span>P</span>
                <span class="inline-flex items-center gap-1"><span class="w-2 h-2 rounded-full bg-amber-500 inline-block"></span>S</span>
                <span class="inline-flex items-center gap-1"><span class="w-2 h-2 rounded-full bg-emerald-600 inline-block"></span>Cl</span>
              </div>
              <button id="btnToggleMolSpin" class="pill-btn active !py-1 !text-[11px]">Auto-Spin: On</button>
              <button id="btnResetAllMol3D" class="pill-btn !py-1 !text-[11px]">Reset Views</button>
            </div>
          </div>
          <div id="molCardsGrid" class="grid grid-cols-1 xl:grid-cols-2 gap-3.5"></div>
        </div>

        <!-- TAB 2: Coupled ODEs & World-Model Sim-to-Real Trajectories -->
        <div id="tab-trajectories" class="hidden p-4 space-y-3">
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-semibold text-slate-800">Coupled ODE &amp; AC-JEPA Sim-to-Real Rollout (90% Conformal Band)</span>
            <span id="regimeBadge" class="text-[10.5px] mono px-2 py-0.5 rounded bg-slate-100 text-slate-600">arrhenius_michaelis_menten</span>
          </div>
          <canvas id="odeCanvas" width="640" height="260" class="w-full rounded-lg bg-white border border-slate-200 block"></canvas>
          <div class="grid grid-cols-3 gap-3 text-center">
            <div class="p-2.5 rounded-lg bg-slate-50 border border-slate-200/80">
              <div class="text-[10.5px] text-slate-500">Sim vs Real Conv. Gap</div>
              <div id="wmGapStat" class="text-sm font-semibold text-slate-800 mono mt-0.5">0.012</div>
            </div>
            <div class="p-2.5 rounded-lg bg-slate-50 border border-slate-200/80">
              <div class="text-[10.5px] text-slate-500">Mean 90% Conformal Radius</div>
              <div id="wmUncStat" class="text-sm font-semibold text-sky-700 mono mt-0.5">±0.031</div>
            </div>
            <div class="p-2.5 rounded-lg bg-slate-50 border border-slate-200/80">
              <div class="text-[10.5px] text-slate-500">Tip Delivery Bias</div>
              <div id="wmTipBiasStat" class="text-sm font-semibold text-violet-700 mono mt-0.5">-0.54%</div>
            </div>
          </div>
        </div>

        <!-- TAB 3: Multi-Instrument Gantt & Safety Rule Audit -->
        <div id="tab-timeline" class="hidden p-4 space-y-4">
          <div class="space-y-1.5">
            <div class="flex items-center justify-between text-xs">
              <span class="font-semibold text-slate-800">Multi-Instrument Timeline (click bar to jump)</span>
              <span id="ganttMeta" class="mono text-slate-500 text-[11px]">11 ops · 70.9m</span>
            </div>
            <canvas id="ganttCanvas" width="640" height="118" class="w-full rounded-lg bg-white border border-slate-200 block cursor-pointer"></canvas>
          </div>

          <div class="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1.5 text-xs">
            <div class="flex items-center justify-between gap-2">
              <span class="text-slate-600 font-medium">Python Rule Audit: <strong id="leanVerdictTxt" class="text-emerald-700">VERIFIED GO (0 violations)</strong></span>
              <span class="text-slate-400 mono text-[11px]">python_rule_check</span>
            </div>
            <div id="leanSummaryTxt" class="text-slate-600 text-[11.5px] leading-relaxed">All mass, tip-hygiene, thermal-material, and volume invariants satisfied.</div>
            <div class="pt-1.5 border-t border-slate-200 text-[11px] mono text-slate-500 truncate">
              HIL Bus: <span id="busFrameTxt" class="text-slate-700">STS3215 ff ff fe 74 83 29 07 00 08 [120B CRC · 0.075ms]</span>
            </div>
          </div>
        </div>

        <!-- TAB 4: Rollout History, Comparison, Export & Real Outcome Backfill -->
        <div id="tab-history" class="hidden p-4 space-y-3.5 text-xs">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <span id="historyStatusTxt" class="text-[11px] text-slate-500">Rollouts auto-saved locally in browser storage.</span>
            <div class="flex flex-wrap items-center gap-1.5">
              <button id="btnRunCritic" class="pill-btn hidden">Run Critic</button>
              <button id="btnExportJsonl" class="pill-btn">Export JSONL</button>
              <button id="btnExportPosttrain" class="pill-btn">Export Post-train Pairs</button>
              <button id="btnClearHistory" class="pill-btn">Clear</button>
            </div>
          </div>

          <div id="criticBanner" class="hidden p-3 rounded-lg border border-slate-200 bg-slate-50 space-y-1">
            <div class="flex items-center justify-between gap-2">
              <span class="font-semibold text-slate-800">Pre-execution Critic: <span id="criticDecisionLbl" class="mono"></span></span>
              <span id="criticFormalLbl" class="text-[10.5px] mono text-slate-500"></span>
            </div>
            <div id="criticFeedbackTxt" class="text-[11px] text-slate-600 leading-relaxed"></div>
          </div>

          <div class="p-3 rounded-lg bg-slate-50 border border-slate-200/80 space-y-2">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <span class="font-semibold text-slate-700 text-[11.5px]">Compare 2 Runs</span>
              <div class="flex flex-wrap items-center gap-1.5">
                <select id="cmpRunA" class="field-input !w-auto !py-1 text-[11px] mono"></select>
                <span class="text-slate-400 text-[11px]">vs</span>
                <select id="cmpRunB" class="field-input !w-auto !py-1 text-[11px] mono"></select>
              </div>
            </div>
            <div id="cmpDiffBox" class="text-[11px] mono text-slate-600 leading-relaxed">Run at least 2 rollouts to compare KPI deltas and parameter diffs.</div>
          </div>

          <div id="historyList" class="space-y-2 max-h-64 overflow-y-auto pr-0.5"></div>
        </div>
      </div>
    </main>
  </div>

  <!-- Full 55-Protocol Quantitative Benchmark Modal -->
  <div id="ledgerModal" class="fixed inset-0 z-50 hidden bg-slate-900/45 backdrop-blur-sm p-4 md:p-8 overflow-y-auto">
    <div class="max-w-5xl mx-auto card overflow-hidden shadow-xl">
      <div class="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between bg-slate-50">
        <div>
          <h2 class="text-sm font-semibold text-slate-900">55-Protocol Sim-to-Real Verification Ledger</h2>
          <p class="text-xs text-slate-500 mt-0.5">Click any row to load into the studio</p>
        </div>
        <button id="btnCloseModal" class="pill-btn">Close</button>
      </div>
      <div class="overflow-x-auto max-h-[75vh]">
        <table class="w-full text-left border-collapse text-xs">
          <thead class="bg-slate-50 text-slate-500 sticky top-0 border-b border-slate-200">
            <tr>
              <th class="p-2.5">Protocol</th>
              <th class="p-2.5">Family</th>
              <th class="p-2.5">Format</th>
              <th class="p-2.5">Steps</th>
              <th class="p-2.5">Makespan</th>
              <th class="p-2.5">Assay Z'</th>
              <th class="p-2.5">%CV</th>
              <th class="p-2.5">Rule Audit</th>
            </tr>
          </thead>
          <tbody id="ledgerTableBody" class="divide-y divide-slate-100"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- Expanded 2D & 3D Molecule Inspector Modal -->
  <div id="molModal" class="fixed inset-0 z-50 hidden bg-slate-900/50 backdrop-blur-sm p-4 md:p-8 overflow-y-auto">
    <div class="max-w-4xl mx-auto card bg-white overflow-hidden shadow-xl">
      <div class="px-5 py-3.5 border-b border-slate-200 bg-slate-50/80 flex items-center justify-between gap-3">
        <div class="min-w-0">
          <div class="flex items-center gap-2 flex-wrap">
            <h3 id="molModalTitle" class="text-sm font-semibold text-slate-900 truncate">Molecule</h3>
            <span id="molModalBadge" class="px-2 py-0.5 rounded-full text-[10px] font-medium mono bg-sky-50 text-sky-700 border border-sky-200">RDKit 2D+3D</span>
          </div>
          <div id="molModalMeta" class="text-[11px] text-slate-500 mono mt-0.5"></div>
        </div>
        <div class="flex items-center gap-1.5 shrink-0">
          <button id="btnMolModalLabels" class="pill-btn !py-1">Labels: On</button>
          <button id="btnMolModalSpin" class="pill-btn active !py-1">Spin</button>
          <button id="btnMolModalReset" class="pill-btn !py-1">Reset</button>
          <button id="btnCloseMolModal" class="pill-btn !py-1">Close</button>
        </div>
      </div>
      <div class="p-5 grid grid-cols-1 md:grid-cols-2 gap-4 bg-white">
        <div class="space-y-1.5">
          <div class="text-[11px] font-semibold text-slate-500 uppercase tracking-wider">2D Structure</div>
          <div id="molModal2D" class="h-[300px] rounded-xl border border-slate-200 bg-white p-3 flex items-center justify-center"></div>
        </div>
        <div class="space-y-1.5">
          <div class="flex items-center justify-between">
            <span class="text-[11px] font-semibold text-slate-500 uppercase tracking-wider">Interactive 3D Conformer</span>
            <span class="text-[10.5px] text-slate-400">Drag to rotate · Scroll to zoom</span>
          </div>
          <div class="h-[300px] rounded-xl border border-slate-200 bg-slate-50 overflow-hidden relative">
            <canvas id="molModal3DCanvas" class="mol-3d-canvas"></canvas>
          </div>
        </div>
      </div>
      <div class="px-5 py-3 border-t border-slate-100 bg-slate-50/60 space-y-1 text-xs">
        <div id="molModalNote" class="text-slate-600"></div>
        <div id="molModalSmiles" class="mono text-[11px] text-slate-500 break-all"></div>
      </div>
    </div>
  </div>

  <script>
    const LEDGER = __EMBEDDED_LEDGER_JSON__;
  </script>
  <script>
    (function () {
      'use strict';

      // =========================================================================
      // 1. FIRST-PRINCIPLES REAGENT, LABWARE MATERIAL & TIP MATERIAL CATALOGS
      // =========================================================================
      const REAGENTS = {
        aqueous_pbs: { label: 'Aqueous PBS / Tris', rho: 1005, muMult: 1.00, gamma: 0.0720, psatMult: 1.00, tFreeze: 0.0, tOpt: 37.0, tMelt: 64.0, organic: false, rgb: [0.20, 0.75, 0.98] },
        glycerol_50_mastermix: { label: '50% Glycerol Mastermix', rho: 1126, muMult: 6.20, gamma: 0.0660, psatMult: 0.48, tFreeze: -22.0, tOpt: 37.0, tMelt: 63.0, organic: false, rgb: [0.68, 0.48, 0.98] },
        ethanol_80_wash: { label: '80% Ethanol Wash', rho: 843, muMult: 1.35, gamma: 0.0245, psatMult: 2.65, tFreeze: -56.0, tOpt: 25.0, tMelt: 78.0, organic: false, rgb: [0.22, 0.92, 0.80] },
        dmso_100_stock: { label: '100% DMSO Stock', rho: 1100, muMult: 2.24, gamma: 0.0435, psatMult: 0.08, tFreeze: 18.5, tOpt: 30.0, tMelt: 110.0, organic: true, rgb: [0.96, 0.72, 0.20] },
        thermolabile_cas9_igg: { label: 'Thermolabile Cas9 / IgG', rho: 1012, muMult: 1.45, gamma: 0.0580, psatMult: 0.95, tFreeze: 0.0, tOpt: 37.0, tMelt: 54.0, organic: false, rgb: [0.20, 0.90, 0.56] },
        thermostable_taq_kod: { label: 'Thermostable Taq / KOD', rho: 1008, muMult: 1.25, gamma: 0.0680, psatMult: 0.96, tFreeze: 0.0, tOpt: 72.0, tMelt: 97.5, organic: false, rgb: [0.98, 0.42, 0.54] }
      };

      const PLATE_MATS = {
        pp_standard: { label: 'Polypropylene (PP)', tauMult: 1.00, tMax: 121.0, adsLoss: 0.0180, solventOk: true, col: [0.84, 0.88, 0.93], rough: 0.30 },
        ps_high_bind: { label: 'Polystyrene (PS Optical)', tauMult: 1.48, tMax: 65.0, adsLoss: 0.0040, solventOk: false, col: [0.92, 0.96, 1.00], rough: 0.12 },
        lobind_fluoropolymer: { label: 'LoBind Fluoropolymer', tauMult: 0.94, tMax: 121.0, adsLoss: 0.0015, solventOk: true, col: [0.78, 0.90, 0.95], rough: 0.22 },
        quartz_uv_coc: { label: 'Quartz / UV-COC', tauMult: 0.42, tMax: 130.0, adsLoss: 0.0080, solventOk: true, col: [0.74, 0.88, 0.99], rough: 0.08 },
        ptfe_borosilicate: { label: 'PTFE / Borosilicate', tauMult: 0.50, tMax: 220.0, adsLoss: 0.0010, solventOk: true, col: [0.93, 0.94, 0.92], rough: 0.36 }
      };

      const TIP_MATS = {
        virgin_pp_tip: { label: 'Virgin PP Tip', filmPct: 1.25, cvMult: 1.00 },
        low_retention_ptfe_tip: { label: 'Low-Retention PTFE Tip', filmPct: 0.18, cvMult: 0.86 },
        conductive_carbon_lls_tip: { label: 'Conductive Carbon LLS Tip', filmPct: 0.35, cvMult: 0.62 }
      };

      // =========================================================================
      // 2. APPLICATION STATE & STEP-SYNCHRONIZED PLAYBACK CONTROLLER
      // =========================================================================
      const protocols = LEDGER.protocols;
      let activeProto = protocols.find(p => p.protocol_id === 'twins/crispr_rnp_cleavage') || protocols[0];
      let activeFam = 'all';

      // Mutable live-edited working state for the selected protocol
      let workingSteps = [];
      let isUserModified = false;
      let selectedEditIdx = 0;
      let reagentId = 'thermolabile_cas9_igg';
      let plateMatId = 'pp_standard';
      let tipMatId = 'virgin_pp_tip';

      // Playback cursor: in Step-Sync mode, stepCursor = activeStepIdx + subFrac (0..N)
      let stepSyncMode = true;
      let stepCursor = 0.0; // continuous float in [0, simState.steps.length)
      let playing = true;
      let playSpeed = 1.0;
      let estop = false;
      let plateMode = 'vol';
      let pipMode = 0; // 0: RGB+COCO, 1: Depth, 2: Semantic Seg
      let camPreset = 'auto';

      // Output of live in-browser coupled multi-physics solver
      let simState = null;

      // DOM elements
      let baselineMetrics = null;
      let activeTab = 'summary';
      let jsonMode = false;
      let domainGapScale = 1.0;

      const elSearch = document.getElementById('searchBox');
      const elFamSel = document.getElementById('famSelect');
      const elProtoSel = document.getElementById('protoSelect');
      const elProtoCount = document.getElementById('protoCount');
      const elStepList = document.getElementById('stepScriptList');
      const timeScrubber = document.getElementById('timeScrubber');
      const timeLabel = document.getElementById('timeLabel');
      const sldMu = document.getElementById('sldMu');
      const sldRh = document.getElementById('sldRh');
      const sldGapScale = document.getElementById('sldGapScale');
      const chkZvdShield = document.getElementById('chkZvdShield');
      const chkTwinRepair = document.getElementById('chkTwinRepair');
      const chkFollowActive = document.getElementById('chkFollowActive');

      const selStepOp = document.getElementById('selStepOp');
      const selStepInst = document.getElementById('selStepInst');
      const inpStepSource = document.getElementById('inpStepSource');
      const inpStepDest = document.getElementById('inpStepDest');
      const inpStepVol = document.getElementById('inpStepVol');
      const inpStepConc = document.getElementById('inpStepConc');
      const inpStepTemp = document.getElementById('inpStepTemp');
      const inpStepDur = document.getElementById('inpStepDur');
      const inpStepMix = document.getElementById('inpStepMix');
      const inpStepRpm = document.getElementById('inpStepRpm');
      const inpStepWl = document.getElementById('inpStepWl');
      const selStepPipette = document.getElementById('selStepPipette');
      const chkStepNewTip = document.getElementById('chkStepNewTip');
      const chkStepSealed = document.getElementById('chkStepSealed');
      const inpStepNote = document.getElementById('inpStepNote');

      const selReagent = document.getElementById('selReagent');
      const selPlateFmt = document.getElementById('selPlateFmt');
      const selPlateMat = document.getElementById('selPlateMat');
      const selTipMat = document.getElementById('selTipMat');
      const txtRawJson = document.getElementById('txtRawJson');
      const jsonErrBanner = document.getElementById('jsonErrBanner');

      function formatDuration(sec) {
        if (sec < 120) return sec.toFixed(1) + 's';
        if (sec < 5400) return (sec / 60).toFixed(1) + 'm';
        return (sec / 3600).toFixed(2) + 'h';
      }

      function normalizeWell(raw, fmt) {
        const s = String(raw || 'A01').trim().toUpperCase();
        if (s.startsWith('RES:') || s.startsWith('TRASH') || s.startsWith('TIPRACK') || s.startsWith('PIPETTE') || s.startsWith('VIAL')) return raw;
        const part = s.includes(':') ? s.split(':').pop() : s;
        const m = part.match(/^([A-P])(\d{1,2})$/);
        if (!m) return 'A01';
        const maxR = fmt === 384 ? 15 : 7;
        const maxC = fmt === 384 ? 24 : 12;
        const r = Math.min(maxR, m[1].charCodeAt(0) - 65);
        const c = Math.max(1, Math.min(maxC, parseInt(m[2], 10)));
        return String.fromCharCode(65 + r) + String(c).padStart(2, '0');
      }

      // Clone initial steps from protocol (either TwinJEPA-repaired timeline or raw un-repaired steps)
      function extractInitialSteps(proto, useRepair) {
        if (!useRepair && proto.raw_steps && proto.raw_steps.length) {
          return proto.raw_steps.map((s, idx) => ({
            step_index: idx,
            op: s.op,
            instrument: s.pipette_model && s.pipette_model.includes('p20') && s.instrument === 'liquid_handler' ? 'liquid_handler_p20' : s.instrument,
            source: s.source,
            dest: s.dest,
            volume_ul: Number(s.volume_ul || 0),
            mix_cycles: Number(s.mix_cycles || 0),
            target_temp_c: Number(s.temp_c || 25.0),
            duration_s: Math.max(0.5, Number(s.duration_s || 4.0)),
            rpm_or_rcf: Number(s.rpm_or_rcf || 0),
            wavelength_nm: Number(s.wavelength_nm || proto.wavelength_nm || 450),
            pipette_model: s.pipette_model || 'p300_single_gen2',
            new_tip: s.new_tip !== false,
            sealed: Boolean(s.sealed),
            note: s.note || ''
          }));
        }
        return proto.step_timeline.map((s, idx) => ({
          step_index: idx,
          op: s.op,
          instrument: (s.pipette_model && s.pipette_model.includes('p20') && s.instrument === 'liquid_handler') ? 'liquid_handler_p20' : s.instrument,
          source: s.source,
          dest: s.dest,
          volume_ul: Number(s.volume_ul || 0),
          mix_cycles: Number(s.mix_cycles !== undefined ? s.mix_cycles : (s.op === 'mix' ? 4 : 0)),
          target_temp_c: Number(s.target_temp_c !== undefined ? s.target_temp_c : (s.op === 'incubate' ? s.temp_c : 25.0)),
          duration_s: Math.max(0.5, Number(s.duration_s !== undefined ? s.duration_s : Math.max(1.0, (s.t_end_s || 4) - (s.t_start_s || 0)))),
          rpm_or_rcf: Number(s.rpm_or_rcf || 0),
          wavelength_nm: Number(s.wavelength_nm || proto.wavelength_nm || 450),
          pipette_model: s.pipette_model || 'p300_single_gen2',
          new_tip: s.new_tip !== false,
          sealed: Boolean(s.sealed),
          note: s.note || ''
        }));
      }

      // =========================================================================
      // 3. REAL-TIME IN-BROWSER FIRST-PRINCIPLES MULTI-PHYSICS & LEAN 4 SOLVER
      // =========================================================================
      function waterViscosityPaS(tempC) {
        const tc = Math.max(2.0, Math.min(99.0, tempC));
        return 2.414e-5 * Math.pow(10.0, 247.8 / (tc + 133.15));
      }
      function antoinePsatPa(tempC) {
        const tc = Math.max(1.0, Math.min(100.0, tempC));
        return Math.pow(10.0, 8.07131 - 1730.63 / (233.426 + tc)) * 133.322368;
      }
      function vaporDiffM2S(tempC) {
        const tk = Math.max(274.15, tempC + 273.15);
        return 2.42e-5 * Math.pow(tk / 293.15, 1.75);
      }
      function pipetteDeliveryUl(targetUl, tempC, inst, durS) {
        if (targetUl <= 0) return { delivered: 0, biasPct: 0 };
        const reag = REAGENTS[reagentId] || REAGENTS.aqueous_pbs;
        const tipM = TIP_MATS[tipMatId] || TIP_MATS.virgin_pp_tip;
        const isPos = inst === 'positive_displacement' || inst === 'chemputer';
        const isP20 = inst === 'liquid_handler_p20';
        const vDead = isPos ? 0.0 : (isP20 ? 28.0 : 340.0);
        const rTip = isP20 ? 0.00022 : 0.00042;
        const lEff = isP20 ? 0.0021 : 0.0038;
        const tAsp = Math.max(0.18, Math.min(4.0, durS * 0.22));
        const qM3S = (targetUl * 1e-9) / tAsp;
        const mu = waterViscosityPaS(tempC) * reag.muMult;
        const dpVisc = (8.0 * mu * lEff * qM3S) / (Math.PI * Math.pow(rTip, 4));
        const hCol = Math.min(0.038, 0.006 + (targetUl / 300.0) * 0.026);
        const dpHydro = reag.rho * 9.80665 * hCol;
        let dv = -vDead * ((dpHydro + dpVisc) / 101325.0);
        if (reag.muMult > 1.35 && !isPos) {
          dv -= targetUl * (tipM.filmPct * 0.01) * Math.min(3.5, (reag.muMult - 1.0) / 2.2);
        }
        if (!isP20 && !isPos && targetUl > 0 && targetUl < 20.0) {
          dv -= 0.045 * (20.0 - targetUl);
        }
        const deliv = Math.max(0.05, targetUl + dv);
        return { delivered: deliv, biasPct: 100.0 * (deliv - targetUl) / Math.max(targetUl, 1e-6) };
      }

      function jetMixingIndex(prevEta, mixCycles, strokeUl, wellUl, tempC, orbitalBoost) {
        if (wellUl <= 1e-6) return prevEta;
        const reag = REAGENTS[reagentId] || REAGENTS.aqueous_pbs;
        const mu = waterViscosityPaS(tempC) * reag.muMult;
        const re = (reag.rho * 0.35 * 0.0008) / Math.max(mu, 1e-5);
        const kJet = 0.42 + 0.18 * Math.tanh(re / 220.0);
        const effCyc = Math.max(0.65, mixCycles + 0.65 + (orbitalBoost || 0));
        const ratio = Math.min(1.0, Math.max(0.15, strokeUl / Math.max(wellUl, 1.0)));
        const gain = 1.0 - Math.exp(-kJet * effCyc * ratio);
        return Math.min(0.9995, 1.0 - (1.0 - prevEta) * (1.0 - gain));
      }

      function evapRateUlS(tempC, wellUl, fmt, rh, sealed) {
        const reag = REAGENTS[reagentId] || REAGENTS.aqueous_pbs;
        const sealFactor = sealed ? 0.992 : 0.0;
        const rW = fmt === 96 ? 0.00343 : 0.00182;
        const hW = fmt === 96 ? 0.01067 : 0.01156;
        const area = Math.PI * rW * rW;
        const hLiq = Math.min(hW * 0.92, (Math.max(1.0, wellUl) * 1e-9) / area);
        const lEff = (hW - hLiq) + 0.7854 * rW + 0.0125;
        const tk = Math.max(274.15, tempC + 273.15);
        const dVap = vaporDiffM2S(tempC);
        const pSat = antoinePsatPa(tempC) * reag.psatMult;
        const cSat = (0.01801528 * pSat) / (8.3144626 * tk);
        const dmKgS = (area * dVap / lEff) * cSat * Math.max(0.0, 1.0 - rh) * (1.0 - sealFactor);
        return (dmKgS / (reag.rho / 1000.0)) * 1e6;
      }

      function arrheniusRate(tempC, tOptC, tMeltC) {
        const tk = tempC + 273.15, tref = tOptC + 273.15, tm = tMeltC + 273.15;
        const kArr = Math.exp(Math.max(-60, Math.min(60, -(48500 / 8.31446) * (1 / tk - 1 / tref))));
        const dArg = Math.max(-60, Math.min(60, (340000 / 8.31446) * (1 / tm - 1 / tk)));
        return kArr / (1.0 + Math.exp(dArg));
      }

      function stepBesselSlosh(eta, etaDot, aLat, dt, zvdOn) {
        const reag = REAGENTS[reagentId] || REAGENTS.aqueous_pbs;
        const R = 0.0072, hFill = 0.022, xi = 1.8411838;
        const omSq = ((9.80665 * xi / R) + (reag.gamma * Math.pow(xi, 3) / (reag.rho * Math.pow(R, 3)))) * Math.tanh(xi * hFill / R);
        const om = Math.sqrt(Math.max(1.0, omSq));
        const nu = (1e-6 * reag.muMult);
        const zeta = Math.min(0.28, 2.8 * Math.sqrt(nu / (om * R * R))) + (zvdOn ? 0.32 : 0.02);
        const gain = (2.0 * R) / (xi * xi - 1.0);
        const drive = gain * om * om * ((aLat * (zvdOn ? 0.34 : 1.0)) / 9.80665);
        const nSub = Math.max(10, Math.ceil(dt * om / 0.15));
        const h = dt / nSub;
        let e = eta, ed = etaDot, pk = Math.abs(e);
        for (let i = 0; i < nSub; i++) {
          const acc = -om * om * e - 2 * zeta * om * ed + drive;
          ed += acc * h;
          e += ed * h;
          if (Math.abs(e) > pk) pk = Math.abs(e);
        }
        return { e, ed, pk };
      }

      function stationGroupOf(inst) {
        if (['incubator', 'centrifuge', 'washer', 'plate_reader', 'ur5e_bimanual'].includes(inst)) return 'B';
        if (inst === 'microduck') return 'CORRIDOR';
        return 'A';
      }

      function cloneWellMap(obj) {
        const out = {};
        for (const k in obj) out[k] = obj[k];
        return out;
      }

      function computeOpticalForWells(wellVol, wellSolute, wellMix, convProg, fmt) {
        const rCm = fmt === 96 ? 0.343 : 0.182;
        const areaCm2 = Math.PI * rCm * rCm;
        const pMat = PLATE_MATS[plateMatId] || PLATE_MATS.pp_standard;
        const keys = Object.keys(wellVol);
        const rawC = {};
        let cMax = 1e-6;
        keys.forEach(w => {
          rawC[w] = (wellSolute[w] || 0) * (1.0 - pMat.adsLoss) / Math.max(wellVol[w], 1.0);
          if (rawC[w] > cMax) cMax = rawC[w];
        });
        const concNorm = {}, optical = {};
        keys.forEach(w => {
          const cn = Math.min(1.5, rawC[w] / cMax);
          concNorm[w] = cn;
          const em = wellMix[w] !== undefined ? wellMix[w] : 0.85;
          const pathCm = ((wellVol[w] * 1e-3) / areaCm2) * 1.03;
          let sig = 0.05;
          if (activeProto.kinetic_regime === 'hill_langmuir_binding') {
            sig = 0.08 + 1.85 * convProg * em * (Math.pow(cn, 1.15) / (0.22 + Math.pow(cn, 1.15)));
          } else if (activeProto.kinetic_regime === 'pcr_thermal_cycling') {
            sig = 120.0 + 4800.0 * convProg * em * (1.0 - Math.exp(-3.2 * cn));
          } else if (activeProto.readout_unit.includes('RFU') || activeProto.readout_unit.includes('RLU')) {
            sig = 45.0 + 2400.0 * convProg * em * cn * Math.exp(-0.12 * cn);
          } else {
            sig = 0.042 + 2.45 * (0.35 + 0.65 * convProg) * em * cn * pathCm;
          }
          optical[w] = Math.max(0.01, sig);
        });
        return { concNorm, optical };
      }

      // Main Live Coupled Physics & Python Rule Invariant Solver (< 3 ms per run!)
      function simulateLiveProtocol() {
        const fmt = activeProto.plate_format;
        const maxCap = fmt === 96 ? 360.0 : 112.0;
        const headspaceM = fmt === 96 ? 0.0052 : 0.0034;
        const muFloor = parseFloat(sldMu.value);
        const rh = parseFloat(sldRh.value) / 100.0;
        const zvdOn = chkZvdShield.checked;
        const reag = REAGENTS[reagentId] || REAGENTS.aqueous_pbs;
        const pMat = PLATE_MATS[plateMatId] || PLATE_MATS.pp_standard;
        const tipM = TIP_MATS[tipMatId] || TIP_MATS.virgin_pp_tip;

        const initRes = Object.assign({ 'res:1': 5000, 'res:2': 5000, 'res:3': 5000, 'res:4': 5000 }, activeProto.initial_reservoirs_ul || {});
        const resVol = cloneWellMap(initRes);
        const wellVol = {}, wellSolute = {}, wellMix = {}, wellEvap = {}, wellOverflow = {}, wellContam = {};
        const violations = [];

        let tCur = 0.0, tBlock = 24.5, tLiq = 24.5, cumEvap = 0.0, convProg = 0.02;
        let etaS = 0.0, etaSD = 0.0, peakSlosh = 0.0, minZmp = 52.5;
        let hasTip = false, tipTaintedBy = null, pendingAspVol = 0.0, pendingAspConc = 0.6;
        const biases = [];

        const stepSnaps = [];
        const traceT = [0], traceTb = [tBlock], traceTl = [tLiq], traceX = [convProg], traceSl = [0.03];
        let prevStationGroup = 'A';
        let prevInst = 'liquid_handler';

        workingSteps.forEach((st, idx) => {
          const dur = Math.max(0.5, Number(st.duration_s || 4.0));
          const tStart = tCur;
          const preVol = cloneWellMap(wellVol);
          const preMix = cloneWellMap(wellMix);
          const preEvap = cloneWellMap(wellEvap);
          const preRes = cloneWellMap(resVol);
          const preOpt = computeOpticalForWells(preVol, wellSolute, preMix, convProg, fmt);
          const preHasTip = hasTip;
          const preTipDirty = Boolean(tipTaintedBy);

          const curGroup = stationGroupOf(st.instrument);
          const needsInterStationTransfer = (curGroup !== prevStationGroup) || st.instrument === 'microduck' || st.instrument === 'ur5e_bimanual';

          // Deterministic rule checks on this step
          if (st.target_temp_c > pMat.tMax + 0.1 && ['incubate', 'spin', 'mix'].includes(st.op)) {
            violations.push(`STEP_${idx + 1}_MATERIAL_THERMAL_WARP: ${pMat.label} warps at ${st.target_temp_c}°C > ${pMat.tMax}°C max`);
          }
          if (reag.organic && !pMat.solventOk && st.volume_ul > 0) {
            violations.push(`STEP_${idx + 1}_SOLVENT_INCOMPATIBLE: ${reag.label} attacks ${pMat.label} matrix`);
          }
          if (st.target_temp_c < reag.tFreeze - 0.1 && ['incubate', 'spin'].includes(st.op)) {
            violations.push(`STEP_${idx + 1}_REAGENT_CRYSTALLIZATION: ${reag.label} freezes at ${st.target_temp_c}°C < ${reag.tFreeze}°C`);
          }
          if (st.target_temp_c > reag.tMelt + 2.0 && st.op === 'incubate' && activeProto.kinetic_regime !== 'pcr_thermal_cycling') {
            violations.push(`STEP_${idx + 1}_THERMAL_DENATURATION: ${st.target_temp_c}°C exceeds ${reag.label} Tm=${reag.tMelt}°C`);
          }
          if (['transfer', 'aspirate'].includes(st.op) && st.instrument === 'liquid_handler' && st.volume_ul > 0 && st.volume_ul < 20.0) {
            violations.push(`STEP_${idx + 1}_PIPETTE_UNDER_RANGE: ${st.volume_ul.toFixed(1)}µL < 20µL P300 minimum (switch to OT-Flex P20)`);
          }
          if (['transfer', 'aspirate'].includes(st.op) && st.instrument === 'liquid_handler_p20' && st.volume_ul > 20.0) {
            violations.push(`STEP_${idx + 1}_PIPETTE_OVER_RANGE: ${st.volume_ul.toFixed(1)}µL > 20µL P20 capacity (switch to P300)`);
          }

          const srcLow = String(st.source || '').toLowerCase();
          const isActiveStock = ['dye','drug','cas9','dna','cdna','mastermix','protein','lysate','supernatant','elute','bromide','haucl4','catalyst','substrate','res:1','res:2','reagent_a','stock'].some(k => srcLow.includes(k));

          let stepDeliveredUl = st.volume_ul;
          let stepFault = false;

          if (st.op === 'drop_tip') {
            hasTip = false; tipTaintedBy = null;
          } else if (st.op === 'pick_up_tip') {
            hasTip = true; tipTaintedBy = null;
          } else if (st.op === 'aspirate') {
            if (st.new_tip) { hasTip = true; tipTaintedBy = null; }
            if (st.note === 'reused_dirty_tip' || (tipTaintedBy && tipTaintedBy !== st.source)) {
              violations.push(`STEP_${idx + 1}_TIP_CROSS_CONTAMINATION: dirty tip (${tipTaintedBy || 'prior well'}) aspirated ${st.source}`);
              stepFault = true;
            }
            if (resVol[st.source] !== undefined) {
              if (resVol[st.source] < st.volume_ul - 1e-6) {
                violations.push(`STEP_${idx + 1}_EMPTY_RESERVOIR_CAVITATION: ${st.source} has ${resVol[st.source].toFixed(1)}µL < ${st.volume_ul.toFixed(1)}µL`);
                stepFault = true;
              }
              resVol[st.source] = Math.max(0, resVol[st.source] - st.volume_ul);
            }
            const d = pipetteDeliveryUl(st.volume_ul, tLiq, st.instrument, dur);
            stepDeliveredUl = resVol[st.source] === 0 && stepFault ? 0.5 : d.delivered;
            biases.push(d.biasPct);
            pendingAspVol = stepDeliveredUl;
            const sw = normalizeWell(st.source, fmt);
            if (wellVol[sw] > 1e-6) {
              const cs = (wellSolute[sw] || 0) / wellVol[sw];
              const tk = Math.min(wellVol[sw], pendingAspVol);
              wellVol[sw] -= tk;
              wellSolute[sw] = Math.max(0, (wellSolute[sw] || 0) - tk * cs);
              pendingAspConc = cs;
            } else {
              pendingAspConc = isActiveStock ? 1.0 : 0.08;
            }
            hasTip = true;
            tipTaintedBy = st.source;
          } else if (st.op === 'dispense') {
            const dw = normalizeWell(st.dest, fmt);
            if (!String(dw).toLowerCase().startsWith('res:')) {
              const vAdd = pendingAspVol > 0 ? pendingAspVol : st.volume_ul;
              stepDeliveredUl = vAdd;
              wellVol[dw] = (wellVol[dw] || 0) + vAdd;
              wellSolute[dw] = (wellSolute[dw] || 0) + vAdd * pendingAspConc;
              wellMix[dw] = jetMixingIndex(wellMix[dw] || 0.32, st.mix_cycles, vAdd, wellVol[dw], tLiq, 0);
              if (wellVol[dw] > maxCap + 1e-6) {
                violations.push(`STEP_${idx + 1}_WELL_MENISCUS_OVERFLOW: Well ${dw} reaches ${wellVol[dw].toFixed(1)}µL > ${maxCap}µL cap`);
                wellOverflow[dw] = true; stepFault = true;
              }
              tipTaintedBy = dw;
            }
            pendingAspVol = 0;
          } else if (st.op === 'transfer' || st.op === 'quench') {
            if (st.new_tip) { hasTip = true; tipTaintedBy = null; }
            else if (tipTaintedBy && tipTaintedBy !== st.source) {
              violations.push(`STEP_${idx + 1}_TIP_CROSS_CONTAMINATION: reused tip from ${tipTaintedBy} into ${st.source}`);
              stepFault = true;
            }
            if (resVol[st.source] !== undefined) {
              if (resVol[st.source] < st.volume_ul - 1e-6) {
                violations.push(`STEP_${idx + 1}_EMPTY_RESERVOIR_CAVITATION: ${st.source} depleted`);
                stepFault = true;
              }
              resVol[st.source] = Math.max(0, resVol[st.source] - st.volume_ul);
            }
            const d = pipetteDeliveryUl(st.volume_ul, tLiq, st.instrument, dur);
            stepDeliveredUl = d.delivered;
            biases.push(d.biasPct);
            const sw = normalizeWell(st.source, fmt);
            let cSrc = isActiveStock ? 1.0 : 0.08;
            if (wellVol[sw] > 1e-6 && !String(st.source).includes('res')) {
              cSrc = (wellSolute[sw] || 0) / wellVol[sw];
              const tk = Math.min(wellVol[sw], stepDeliveredUl);
              wellVol[sw] -= tk;
              wellSolute[sw] = Math.max(0, (wellSolute[sw] || 0) - tk * cSrc);
            }
            const dw = normalizeWell(st.dest, fmt);
            if (!String(dw).toLowerCase().startsWith('res:') && !String(dw).toLowerCase().startsWith('trash')) {
              wellVol[dw] = (wellVol[dw] || 0) + stepDeliveredUl;
              wellSolute[dw] = (wellSolute[dw] || 0) + stepDeliveredUl * cSrc;
              wellMix[dw] = jetMixingIndex(wellMix[dw] || 0.30, st.mix_cycles, stepDeliveredUl, wellVol[dw], tLiq, 0);
              if (wellVol[dw] > maxCap + 1e-6) {
                violations.push(`STEP_${idx + 1}_WELL_MENISCUS_OVERFLOW: Well ${dw} reaches ${wellVol[dw].toFixed(1)}µL > ${maxCap}µL cap`);
                wellOverflow[dw] = true; stepFault = true;
              }
              if (stepFault) wellContam[dw] = true;
              hasTip = true;
              tipTaintedBy = dw;
            }
          } else if (st.op === 'mix') {
            if (st.note === 'dirty_tip_in_stock') {
              violations.push(`STEP_${idx + 1}_STOCK_CONTAMINATION: dirty tip mixed directly inside stock ${st.dest}`);
              stepFault = true;
            }
            const dw = normalizeWell(st.dest, fmt);
            if (wellVol[dw] > 0) {
              wellMix[dw] = jetMixingIndex(wellMix[dw] || 0.40, Math.max(1, st.mix_cycles || 4), st.volume_ul || 50, wellVol[dw], tLiq, 0);
            }
          } else if (st.op === 'wash') {
            Object.keys(wellVol).forEach(w => {
              wellSolute[w] = (wellSolute[w] || 0) * 0.84;
              wellVol[w] = Math.min(maxCap * 0.55, Math.max(45.0, wellVol[w] * 0.65));
              wellMix[w] = Math.min(0.999, (wellMix[w] || 0.75) + 0.14);
            });
          }

          // Continuous-time 8-substep ODE integration across `dur`
          const nSub = 8, dtSub = dur / nSub;
          const activeW = Object.keys(wellVol);
          const meanV = activeW.length ? activeW.reduce((a, k) => a + wellVol[k], 0) / activeW.length : 100.0;
          const tauTh = Math.max(2.5, (5.5 + 0.095 * meanV) * pMat.tauMult);
          const rampRate = st.instrument === 'thermocycler' ? 4.0 : (st.instrument === 'incubator' ? 1.15 : 2.6);
          const targetTb = ['incubate', 'spin'].includes(st.op) || st.instrument === 'heater_shaker' ? st.target_temp_c : 24.5;
          const effSealed = st.sealed || st.instrument === 'thermocycler';

          for (let ks = 0; ks < nSub; ks++) {
            tCur += dtSub;
            const maxDb = rampRate * dtSub;
            tBlock += Math.max(-maxDb, Math.min(maxDb, targetTb - tBlock));
            const alpha = Math.exp(-dtSub / tauTh);
            const tRelax = tBlock + (tLiq - tBlock) * alpha;
            const evRate = evapRateUlS(0.5 * (tLiq + tRelax), meanV, fmt, rh, effSealed);
            const evStep = evRate * dtSub;
            tLiq = tRelax - Math.min(0.35, 0.012 * evStep);

            if (activeW.length) {
              activeW.forEach(w => {
                const loss = Math.min(wellVol[w] * 0.25, evStep);
                wellVol[w] = Math.max(1.5, wellVol[w] - loss);
                wellEvap[w] = (wellEvap[w] || 0) + loss;
                if (st.instrument === 'heater_shaker') {
                  wellMix[w] = jetMixingIndex(wellMix[w] || 0.5, 1, 35, wellVol[w], tLiq, 0.45);
                }
              });
              cumEvap += evStep * activeW.length;
            }

            const meanMix = activeW.length ? activeW.reduce((a, k) => a + (wellMix[k] || 0.75), 0) / activeW.length : 0.75;
            if (['incubate', 'mix', 'transfer', 'spin'].includes(st.op) || st.instrument === 'heater_shaker') {
              let kEff = 0.0038 * meanMix * arrheniusRate(tLiq, reag.tOpt, reag.tMelt);
              if (activeProto.kinetic_regime === 'pcr_thermal_cycling') {
                kEff = 0.0085 * meanMix * (tLiq > 55 ? 1.35 : 0.15) * (reag.tMelt > 85 ? 1.0 : 0.08);
              } else if (activeProto.kinetic_regime === 'arrhenius_exothermic_coupling') {
                kEff = 0.0024 * meanMix * arrheniusRate(tLiq, 78.0, 130.0);
              }
              const mult = (st.op === 'incubate' || st.instrument === 'heater_shaker') ? 4.2 : 0.5;
              convProg = Math.min(0.996, convProg + kEff * (1.0 - convProg) * dtSub * mult);
              // Irreversible thermal denaturation penalty if held above Tm!
              if (tLiq > reag.tMelt + 3.0 && activeProto.kinetic_regime !== 'pcr_thermal_cycling') {
                convProg *= Math.exp(-0.0025 * (tLiq - reag.tMelt) * dtSub);
              }
            }

            let aLat = 1.4 * Math.cos(1.3 * (ks + 1));
            if (st.instrument === 'microduck' || needsInterStationTransfer) {
              aLat = Math.min(2.1, muFloor * 9.80665 * 0.84) * Math.sin(1.4 * (ks + 1));
              minZmp = Math.min(minZmp, Math.max(14.0, 52.5 - Math.abs(aLat) * 16.5));
            } else if (st.instrument === 'ur5e_bimanual') {
              aLat = 3.35 * Math.sin(1.5 * (ks + 1));
            }
            const sl = stepBesselSlosh(etaS, etaSD, aLat, Math.min(0.25, dtSub), zvdOn);
            etaS = sl.e; etaSD = sl.ed;
            const slRatio = Math.min(1.14, sl.pk / headspaceM);
            if (slRatio > peakSlosh) peakSlosh = slRatio;

            traceT.push(tCur); traceTb.push(tBlock); traceTl.push(tLiq); traceX.push(convProg); traceSl.push(slRatio);
          }

          if (peakSlosh > 1.0) {
            violations.push(`STEP_${idx + 1}_BESSEL_SLOSH_SPILL: η/h_head=${peakSlosh.toFixed(2)} > 1.0 (enable ZVD Slosh Shield)`);
          }

          const postVol = cloneWellMap(wellVol);
          const postMix = cloneWellMap(wellMix);
          const postEvap = cloneWellMap(wellEvap);
          const postRes = cloneWellMap(resVol);
          const postOpt = computeOpticalForWells(postVol, wellSolute, postMix, convProg, fmt);

          stepSnaps.push({
            idx,
            step: st,
            tStart,
            tEnd: tCur,
            dur,
            prevStationGroup,
            curGroup,
            prevInst,
            needsInterStationTransfer,
            deliveredUl: stepDeliveredUl,
            stepFault,
            preVol, postVol,
            preMix, postMix,
            preEvap, postEvap,
            preRes, postRes,
            preConc: preOpt.concNorm, postConc: postOpt.concNorm,
            preOpt: preOpt.optical, postOpt: postOpt.optical,
            preHasTip, postHasTip: hasTip,
            preTipDirty, postTipDirty: Boolean(tipTaintedBy),
            tBlockEnd: tBlock, tLiqEnd: tLiq, convEnd: convProg
          });

          prevStationGroup = curGroup;
          prevInst = st.instrument;
        });

        // Ensure fallback wells if structural
        const finalWells = Object.keys(wellVol);
        if (!finalWells.length) {
          ['A01', 'A02', 'A03', 'A04'].forEach((w, i) => {
            wellVol[w] = 100; wellSolute[w] = 100 * Math.pow(0.8, i); wellMix[w] = 0.95; wellEvap[w] = 0.1;
          });
        }
        const totLiquid = Object.values(wellVol).reduce((a, b) => a + b, 0) + Object.values(wellEvap).reduce((a, b) => a + b, 0);
        const evapPct = 100.0 * Object.values(wellEvap).reduce((a, b) => a + b, 0) / Math.max(totLiquid, 1.0);
        if (evapPct > 12.0) {
          violations.push(`EVAPORATION_CONCENTRATION_DRIFT: ${evapPct.toFixed(1)}% volume lost (enable Foil Sealed or shorten open hold)`);
        }

        const meanBias = biases.length ? biases.reduce((a, b) => a + b, 0) / biases.length : -0.45;
        const baseCv = activeProto.replicate_cv_pct * tipM.cvMult * (1.0 + Math.max(0, Math.abs(meanBias) - 0.8) * 0.18 + (evapPct > 4 ? evapPct * 0.06 : 0));
        const faultPenalty = violations.length ? Math.min(0.55, violations.length * 0.18) : 0.0;
        const cvPct = violations.length ? Math.min(34.0, baseCv + violations.length * 4.8) : baseCv;
        const zPrime = Math.min(1.0, activeProto.assay_z_prime * (0.72 + 0.28 * convProg / Math.max(0.25, activeProto.conversion_mean_trace.slice(-1)[0] || 0.8)) - faultPenalty - (pMat.adsLoss - 0.015) * 1.4);

        // Calibrated AC-JEPA Sim-to-Real Rollout & 90% Conformal Band
        const wmCal = LEDGER.world_model_calibration || {
          conformal_z_multiplier: 1.645, base_uncertainty: 0.018, drift_decay: 0.92,
          visc_coeff: 0.0045, volat_coeff: 0.0080, slip_coeff: 0.0250, thermal_slew_coeff: 0.0030
        };
        const gapSc = domainGapScale || 1.0;
        const viscF = Math.max(0, (reag.muMult - 1.0) * 1.4) * wmCal.visc_coeff;
        const volF = Math.max(0, reag.psatMult - 1.0) * wmCal.volat_coeff * (1.0 - rh);
        const slipF = Math.max(0, 0.35 - muFloor) * wmCal.slip_coeff;
        const traceRealX = [];
        const traceQ05 = [];
        const traceQ95 = [];
        let cumDrift = 0.0, sumGap = 0.0, sumUnc = 0.0, maxDrift = 0.0;
        for (let i = 0; i < traceX.length; i++) {
          const frac = i / Math.max(1, traceX.length - 1);
          const tSlew = Math.abs((traceTl[i] || 25.0) - 25.0) / 50.0;
          const stepBias = gapSc * (viscF + volF + slipF + wmCal.thermal_slew_coeff * tSlew);
          cumDrift = Math.min(0.28, cumDrift * wmCal.drift_decay + stepBias);
          maxDrift = Math.max(maxDrift, cumDrift);
          const uI = gapSc * (wmCal.base_uncertainty + 0.045 * cumDrift + 0.018 * Math.sqrt(frac));
          const simV = traceX[i];
          const realV = Math.max(0, Math.min(1.0, simV * (1.0 - 0.35 * cumDrift)));
          traceRealX.push(realV);
          traceQ05.push(Math.max(0, realV - wmCal.conformal_z_multiplier * uI));
          traceQ95.push(Math.min(1.0, realV + wmCal.conformal_z_multiplier * uI));
          sumGap += Math.abs(simV - realV);
          sumUnc += wmCal.conformal_z_multiplier * uI;
        }
        const wmMeanGap = sumGap / Math.max(1, traceX.length);
        const wmMeanUnc = sumUnc / Math.max(1, traceX.length);

        simState = {
          makespan: Math.max(1.0, tCur),
          stepSnaps,
          wellOverflow,
          wellContam,
          violations,
          evapPct,
          meanBias,
          cvPct,
          zPrime,
          peakSlosh,
          minZmp,
          wmMeanGap,
          wmMeanUnc,
          maxDrift,
          traceT, traceTb, traceTl, traceX, traceRealX, traceQ05, traceQ95, traceSl
        };

        updateStaticKPIsAndStepList();
      }

      // One-Click TwinJEPA Automatic Repair for ANY violation (seeded OR user-created!)
      function runOneClickTwinJepaRepair() {
        const fmt = activeProto.plate_format;
        const maxCap = fmt === 96 ? 360.0 : 112.0;
        const reag = REAGENTS[reagentId] || REAGENTS.aqueous_pbs;
        if (reag.organic && !PLATE_MATS[plateMatId].solventOk) {
          plateMatId = 'pp_standard';
          selPlateMat.value = 'pp_standard';
        }
        const fixed = [];
        const runWell = {};
        workingSteps.forEach((st) => {
          const s = Object.assign({}, st);
          if (s.target_temp_c > PLATE_MATS[plateMatId].tMax) {
            plateMatId = 'pp_standard';
            selPlateMat.value = 'pp_standard';
          }
          if (s.target_temp_c < reag.tFreeze && ['incubate', 'spin'].includes(s.op)) {
            s.target_temp_c = Math.ceil(reag.tFreeze + 4.0);
          }
          if (s.target_temp_c > reag.tMelt && s.op === 'incubate' && activeProto.kinetic_regime !== 'pcr_thermal_cycling') {
            s.target_temp_c = reag.tOpt;
          }
          if (s.source === 'res:3' && (activeProto.initial_reservoirs_ul || {})['res:3'] === 0) {
            s.source = 'res:1';
          }
          if (s.note === 'dirty_tip_in_stock') {
            s.dest = 'A01'; s.note = 'twinjepa_repaired';
          }
          if (s.note === 'reused_dirty_tip' || (!s.new_tip && ['transfer', 'aspirate'].includes(s.op))) {
            fixed.push({ step_index: fixed.length, op: 'drop_tip', instrument: 'liquid_handler', source: 'pipette', dest: 'trash', volume_ul: 0, mix_cycles: 0, target_temp_c: 25, duration_s: 1.8, rpm_or_rcf: 0, wavelength_nm: s.wavelength_nm, pipette_model: s.pipette_model, new_tip: true, sealed: false, note: 'twinjepa_inserted' });
            fixed.push({ step_index: fixed.length, op: 'pick_up_tip', instrument: 'liquid_handler', source: 'tiprack', dest: 'pipette', volume_ul: 0, mix_cycles: 0, target_temp_c: 25, duration_s: 2.0, rpm_or_rcf: 0, wavelength_nm: s.wavelength_nm, pipette_model: s.pipette_model, new_tip: true, sealed: false, note: 'twinjepa_inserted' });
            s.new_tip = true; s.note = 'twinjepa_repaired';
          }
          if (['transfer', 'aspirate'].includes(s.op) && s.instrument === 'liquid_handler' && s.volume_ul > 0 && s.volume_ul < 20.0) {
            s.instrument = 'liquid_handler_p20';
          }
          if (['transfer', 'aspirate'].includes(s.op) && s.instrument === 'liquid_handler_p20' && s.volume_ul > 20.0) {
            s.instrument = 'liquid_handler';
          }
          if (['transfer', 'dispense'].includes(s.op)) {
            const dw = normalizeWell(s.dest, fmt);
            if (!String(dw).startsWith('res')) {
              const avail = Math.max(15.0, maxCap - 30.0 - (runWell[dw] || 0));
              if (s.volume_ul > avail) s.volume_ul = avail;
              runWell[dw] = (runWell[dw] || 0) + s.volume_ul;
            }
          }
          if (s.op === 'incubate' && s.duration_s > 900 && !s.sealed) {
            s.sealed = true;
          }
          s.step_index = fixed.length;
          fixed.push(s);
        });
        chkZvdShield.checked = true;
        chkTwinRepair.checked = true;
        workingSteps = fixed;
        selectedEditIdx = Math.min(selectedEditIdx, workingSteps.length - 1);
        isUserModified = true;
        simulateLiveProtocol();
        syncEditorFromStep(selectedEditIdx);
      }

      // =========================================================================
      // 4. UI SYNCHRONIZATION: PROTOCOL LIST, STEP QUEUE & STEP EDITOR
      // =========================================================================
      function populateProtocolDropdown() {
        const q = elSearch.value.trim().toLowerCase();
        const filtered = protocols.filter(p => {
          if (activeFam !== 'all' && p.family !== activeFam) return false;
          if (!q) return true;
          return p.protocol_id.toLowerCase().includes(q) || p.title.toLowerCase().includes(q) || p.kinetic_regime.toLowerCase().includes(q);
        });
        elProtoCount.textContent = filtered.length;
        elProtoSel.innerHTML = '';
        filtered.forEach(p => {
          const opt = document.createElement('option');
          opt.value = p.protocol_id;
          const tag = p.lean_audit.repaired_by_twinjepa ? '[FAULT-TWIN] ' : '';
          opt.textContent = `${tag}${p.title} (${p.plate_format}w · ${p.num_steps} ops)`;
          if (p.protocol_id === activeProto.protocol_id) opt.selected = true;
          elProtoSel.appendChild(opt);
        });
        if (filtered.length && !filtered.some(p => p.protocol_id === activeProto.protocol_id)) {
          loadProtocol(filtered[0]);
        }
      }

      function syncRawJsonFromState() {
        const payload = {
          protocol_id: activeProto.protocol_id,
          title: activeProto.title,
          plate_format: activeProto.plate_format,
          reagent_id: reagentId,
          labware_material: plateMatId,
          tip_material: tipMatId,
          ambient_rh: parseInt(sldRh.value, 10) / 100.0,
          wet_floor_mu: parseFloat(sldMu.value),
          domain_gap_scale: domainGapScale,
          steps: workingSteps
        };
        txtRawJson.value = JSON.stringify(payload, null, 2);
      }

      function loadProtocol(proto) {
        activeProto = Object.assign({}, proto);
        reagentId = proto.default_reagent_id || 'aqueous_pbs';
        plateMatId = proto.default_labware_material || 'pp_standard';
        tipMatId = proto.default_tip_material || 'virgin_pp_tip';
        selReagent.value = reagentId;
        selPlateMat.value = plateMatId;
        selTipMat.value = tipMatId;
        selPlateFmt.value = String(activeProto.plate_format || 96);

        workingSteps = extractInitialSteps(proto, chkTwinRepair.checked).map(s => Object.assign({ conc_scale: 1.0 }, s));
        isUserModified = false;
        selectedEditIdx = 0;
        stepCursor = 0.0;
        baselineMetrics = null;
        simulateLiveProtocol();
        baselineMetrics = {
          zPrime: simState.zPrime,
          cvPct: simState.cvPct,
          evapPct: simState.evapPct,
          wmMeanGap: simState.wmMeanGap
        };
        updateStaticKPIsAndStepList();
        syncEditorFromStep(0);
        syncRawJsonFromState();
        refreshProtocolMolecules();
      }

      function syncEditorFromStep(idx) {
        if (!workingSteps.length) return;
        selectedEditIdx = Math.max(0, Math.min(workingSteps.length - 1, idx));
        const st = workingSteps[selectedEditIdx];
        document.getElementById('editHeaderLbl').textContent =
          'Step #' + String(selectedEditIdx + 1).padStart(2, '0') + '/' + workingSteps.length + ' · ' + st.op + ' (' + st.source + ' -> ' + st.dest + ')';
        selStepOp.value = [...selStepOp.options].some(o => o.value === st.op) ? st.op : 'transfer';
        selStepInst.value = [...selStepInst.options].some(o => o.value === st.instrument) ? st.instrument : 'liquid_handler';
        inpStepSource.value = st.source || 'res:1';
        inpStepDest.value = st.dest || 'A01';
        inpStepVol.value = st.volume_ul != null ? st.volume_ul : 0;
        inpStepConc.value = st.conc_scale != null ? st.conc_scale : 1.0;
        inpStepTemp.value = st.target_temp_c != null ? st.target_temp_c : 25.0;
        inpStepDur.value = st.duration_s != null ? st.duration_s : 4.0;
        document.getElementById('lblStepDurHuman').textContent = formatDuration(st.duration_s || 4.0);
        inpStepMix.value = st.mix_cycles != null ? st.mix_cycles : 0;
        inpStepRpm.value = st.rpm_or_rcf != null ? st.rpm_or_rcf : 0;
        inpStepWl.value = st.wavelength_nm != null ? st.wavelength_nm : (activeProto.wavelength_nm || 450);
        selStepPipette.value = [...selStepPipette.options].some(o => o.value === st.pipette_model) ? st.pipette_model : 'p300_single_gen2';
        chkStepNewTip.checked = st.new_tip !== false;
        chkStepSealed.checked = Boolean(st.sealed);
        inpStepNote.value = st.note || '';
      }

      function fmtDelta(val, base, digits, suffix, higherIsBetter) {
        if (!base || !isUserModified) return { text: 'baseline', cls: 'text-slate-400' };
        const d = val - base;
        if (Math.abs(d) < Math.pow(10, -digits)) return { text: 'unchanged', cls: 'text-slate-400' };
        const sign = d > 0 ? '+' : '';
        const good = higherIsBetter ? d > 0 : d < 0;
        return { text: sign + d.toFixed(digits) + suffix + ' vs base', cls: good ? 'text-emerald-600' : 'text-amber-700' };
      }

      function updateStaticKPIsAndStepList() {
        const p = activeProto;
        document.getElementById('plateFmtLbl').textContent = p.plate_format + '-Well';
        document.getElementById('readoutUnitLbl').textContent = p.readout_unit;
        document.getElementById('regimeBadge').textContent = p.kinetic_regime;
        document.getElementById('ganttMeta').textContent = workingSteps.length + ' ops · ' + formatDuration(simState.makespan);
        document.getElementById('modifiedBadge').classList.toggle('hidden', !isUserModified);

        document.getElementById('kpiZ').textContent = simState.zPrime.toFixed(3);
        document.getElementById('kpiCv').textContent = simState.cvPct.toFixed(2) + '%';
        document.getElementById('kpiEvap').textContent = simState.evapPct.toFixed(2) + '%';
        document.getElementById('kpiBias').textContent = (simState.wmMeanGap * 100).toFixed(2) + '%';

        document.getElementById('wmGapStat').textContent = simState.wmMeanGap.toFixed(4);
        document.getElementById('wmUncStat').textContent = '±' + simState.wmMeanUnc.toFixed(3);
        document.getElementById('wmTipBiasStat').textContent = (simState.meanBias >= 0 ? '+' : '') + simState.meanBias.toFixed(2) + '%';

        if (baselineMetrics) {
          const dz = fmtDelta(simState.zPrime, baselineMetrics.zPrime, 3, '', true);
          const dc = fmtDelta(simState.cvPct, baselineMetrics.cvPct, 2, '%', false);
          const de = fmtDelta(simState.evapPct, baselineMetrics.evapPct, 2, '%', false);
          const dg = fmtDelta(simState.wmMeanGap * 100, baselineMetrics.wmMeanGap * 100, 2, '%', false);
          const elZ = document.getElementById('kpiZDelta'); elZ.textContent = dz.text; elZ.className = 'text-[10.5px] mono mt-0.5 ' + dz.cls;
          const elC = document.getElementById('kpiCvDelta'); elC.textContent = dc.text; elC.className = 'text-[10.5px] mono mt-0.5 ' + dc.cls;
          const elE = document.getElementById('kpiEvapDelta'); elE.textContent = de.text; elE.className = 'text-[10.5px] mono mt-0.5 ' + de.cls;
          const elG = document.getElementById('kpiBiasDelta'); elG.textContent = isUserModified ? dg.text : '90% conformal'; elG.className = 'text-[10.5px] mono mt-0.5 ' + dg.cls;
          const pill = document.getElementById('rolloutDeltaPill');
          pill.textContent = isUserModified ? ('Updated rollout · Z\' ' + dz.text) : 'Baseline rollout';
          pill.className = 'text-[11px] mono ' + (isUserModified ? 'text-sky-700 font-medium' : 'text-slate-500');
        }

        const vpBadge = document.getElementById('vpBadge');
        const leanV = document.getElementById('leanVerdictTxt');
        const leanS = document.getElementById('leanSummaryTxt');

        if (simState.violations.length > 0) {
          vpBadge.textContent = 'FAULT (' + simState.violations.length + ')';
          vpBadge.className = 'px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-rose-50 text-rose-700 border border-rose-200';
          leanV.textContent = 'INVARIANT BREACH (' + simState.violations.length + ')';
          leanV.className = 'text-rose-700';
          leanS.textContent = simState.violations[0];
        } else if (p.lean_audit.repaired_by_twinjepa || isUserModified) {
          vpBadge.textContent = isUserModified ? 'VERIFIED' : 'REPAIRED';
          vpBadge.className = 'px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-sky-50 text-sky-700 border border-sky-200';
          leanV.textContent = isUserModified ? 'LIVE RULE CHECK GO' : 'REPAIRED GO';
          leanV.className = 'text-sky-700';
          leanS.textContent = isUserModified
            ? ('Verified ' + workingSteps.length + ' edited steps (' + REAGENTS[reagentId].label + ', ' + PLATE_MATS[plateMatId].label + ').')
            : p.lean_audit.repair_summary;
        } else {
          vpBadge.textContent = 'GO';
          vpBadge.className = 'px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200';
          leanV.textContent = 'VERIFIED GO (' + (p.lean_audit.audit_backend || 'python_rule_check') + ')';
          leanV.className = 'text-emerald-700';
          leanS.textContent = p.lean_audit.repair_summary || 'All deterministic Python rule checks satisfied.';
        }

        renderStepListDOM();
      }

      function duplicateStep(idx) {
        const clone = Object.assign({}, workingSteps[idx], { note: 'duplicated' });
        workingSteps.splice(idx + 1, 0, clone);
        workingSteps.forEach((s, i) => { s.step_index = i; });
        isUserModified = true;
        selectedEditIdx = idx + 1;
        simulateLiveProtocol();
        syncEditorFromStep(selectedEditIdx);
        syncRawJsonFromState();
      }

      function moveStep(idx, delta) {
        const target = idx + delta;
        if (target < 0 || target >= workingSteps.length) return;
        const tmp = workingSteps[idx];
        workingSteps[idx] = workingSteps[target];
        workingSteps[target] = tmp;
        workingSteps.forEach((s, i) => { s.step_index = i; });
        isUserModified = true;
        selectedEditIdx = target;
        simulateLiveProtocol();
        syncEditorFromStep(selectedEditIdx);
        syncRawJsonFromState();
      }

      function deleteStep(idx) {
        if (workingSteps.length <= 1) return;
        workingSteps.splice(idx, 1);
        workingSteps.forEach((s, i) => { s.step_index = i; });
        isUserModified = true;
        selectedEditIdx = Math.min(idx, workingSteps.length - 1);
        stepCursor = Math.min(stepCursor, workingSteps.length - 0.01);
        simulateLiveProtocol();
        syncEditorFromStep(selectedEditIdx);
        syncRawJsonFromState();
      }

      function renderStepListDOM() {
        elStepList.innerHTML = '';
        simState.stepSnaps.forEach((sn, idx) => {
          const st = sn.step;
          const row = document.createElement('div');
          row.id = 'step-row-' + idx;
          row.className = 'step-row px-3.5 py-2 cursor-pointer ' + (idx === selectedEditIdx ? 'selected-edit' : '');
          const instShort = st.instrument.replace('liquid_handler_p20', 'P20').replace('liquid_handler', 'P300').replace('positive_displacement', 'PosDisp').replace('heater_shaker', 'Shaker');
          const detail = st.volume_ul > 0
            ? (st.source + ' → ' + st.dest + ' · ' + st.volume_ul + 'µL')
            : (st.source + ' → ' + st.dest + (st.target_temp_c > 26 ? ' · ' + st.target_temp_c + '°C' : ''));
          row.innerHTML =
            '<div class="flex items-center justify-between gap-2">' +
            '  <div class="flex items-center gap-2 min-w-0">' +
            '    <span class="text-[11px] mono text-slate-400 w-5 shrink-0">' + String(idx + 1).padStart(2, '0') + '</span>' +
            '    <span class="px-1.5 py-0.2 rounded text-[10.5px] font-medium bg-slate-100 text-slate-700 mono shrink-0">' + st.op + '</span>' +
            '    <span class="text-xs text-slate-700 truncate">' + detail + '</span>' +
            '  </div>' +
            '  <div class="flex items-center gap-1 shrink-0">' +
            '    <span class="text-[10.5px] mono text-slate-400 mr-1">' + instShort + ' · ' + formatDuration(st.duration_s) + '</span>' +
            '    <button data-act="dup" title="Duplicate step" class="step-act-btn px-1 py-0.2 rounded hover:bg-slate-200 text-[10.5px] text-slate-500">Dup</button>' +
            '    <button data-act="up" title="Move up" class="step-act-btn px-1 py-0.2 rounded hover:bg-slate-200 text-[10.5px] text-slate-500">↑</button>' +
            '    <button data-act="dn" title="Move down" class="step-act-btn px-1 py-0.2 rounded hover:bg-slate-200 text-[10.5px] text-slate-500">↓</button>' +
            '    <button data-act="del" title="Delete step" class="step-act-btn px-1 py-0.2 rounded hover:bg-rose-100 text-[10.5px] text-slate-400 hover:text-rose-700">×</button>' +
            '  </div>' +
            '</div>' +
            '<div id="step-livebar-wrap-' + idx + '" class="hidden mt-1.5">' +
            '  <div class="w-full h-1 bg-slate-200 rounded-full overflow-hidden">' +
            '    <div id="step-livebar-' + idx + '" class="h-full bg-sky-600" style="width:0%"></div>' +
            '  </div>' +
            '</div>';
          row.querySelectorAll('.step-act-btn').forEach(btn => {
            btn.addEventListener('click', (ev) => {
              ev.stopPropagation();
              const act = btn.dataset.act;
              if (act === 'dup') duplicateStep(idx);
              else if (act === 'up') moveStep(idx, -1);
              else if (act === 'dn') moveStep(idx, 1);
              else if (act === 'del') deleteStep(idx);
            });
          });
          row.addEventListener('click', () => {
            stepCursor = idx;
            selectedEditIdx = idx;
            chkFollowActive.checked = false;
            syncEditorFromStep(idx);
            highlightActiveStepDOM(idx, 0, '');
          });
          elStepList.appendChild(row);
        });
      }

      let lastHighlightedIdx = -1;
      function highlightActiveStepDOM(activeIdx, subFrac, subText) {
        const N = simState.stepSnaps.length;
        document.getElementById('stepQueueMeta').textContent =
          'Step ' + (activeIdx + 1) + '/' + N + ' · ' + formatDuration(simState.makespan) + ' total';
        for (let i = 0; i < N; i++) {
          const row = document.getElementById('step-row-' + i);
          const wrap = document.getElementById('step-livebar-wrap-' + i);
          if (!row) continue;
          const isRunning = i === activeIdx;
          row.classList.toggle('running', isRunning);
          row.classList.toggle('selected-edit', i === selectedEditIdx);
          if (wrap) {
            wrap.classList.toggle('hidden', !isRunning);
            if (isRunning) {
              const bar = document.getElementById('step-livebar-' + i);
              if (bar) bar.style.width = Math.round(subFrac * 100) + '%';
            }
          }
        }
        if (activeIdx !== lastHighlightedIdx) {
          lastHighlightedIdx = activeIdx;
          if (chkFollowActive.checked) {
            syncEditorFromStep(activeIdx);
          }
        }
      }

      function applyStepEditFromInputs() {
        if (!workingSteps[selectedEditIdx]) return;
        const st = workingSteps[selectedEditIdx];
        st.op = selStepOp.value;
        st.instrument = selStepInst.value;
        st.source = inpStepSource.value.trim() || 'res:1';
        st.dest = inpStepDest.value.trim() || 'A01';
        st.volume_ul = Math.max(0.0, Math.min(2000.0, parseFloat(inpStepVol.value) || 0.0));
        st.conc_scale = Math.max(0.05, Math.min(20.0, parseFloat(inpStepConc.value) || 1.0));
        st.target_temp_c = Math.max(2.0, Math.min(105.0, parseFloat(inpStepTemp.value) || 25.0));
        st.duration_s = Math.max(0.5, parseFloat(inpStepDur.value) || 4.0);
        st.mix_cycles = Math.max(0, Math.min(30, parseInt(inpStepMix.value, 10) || 0));
        st.rpm_or_rcf = Math.max(0, Math.min(15000, parseInt(inpStepRpm.value, 10) || 0));
        st.wavelength_nm = Math.max(200, Math.min(900, parseInt(inpStepWl.value, 10) || 450));
        st.pipette_model = selStepPipette.value;
        st.new_tip = chkStepNewTip.checked;
        st.sealed = chkStepSealed.checked;
        st.note = inpStepNote.value.trim();
        document.getElementById('lblStepDurHuman').textContent = formatDuration(st.duration_s);
        isUserModified = true;
        simulateLiveProtocol();
        syncRawJsonFromState();
        refreshProtocolMolecules();
      }

      [selStepOp, selStepInst, inpStepSource, inpStepDest, inpStepVol, inpStepConc, inpStepTemp, inpStepDur, inpStepMix, inpStepRpm, inpStepWl, selStepPipette, chkStepNewTip, chkStepSealed, inpStepNote].forEach(el => {
        el.addEventListener('change', applyStepEditFromInputs);
      });

      document.querySelectorAll('.dur-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          const cur = Math.max(0.5, parseFloat(inpStepDur.value) || 4.0);
          if (btn.dataset.durmult) inpStepDur.value = (cur * parseFloat(btn.dataset.durmult)).toFixed(1);
          if (btn.dataset.duradd) inpStepDur.value = (cur + parseFloat(btn.dataset.duradd)).toFixed(1);
          applyStepEditFromInputs();
        });
      });

      document.getElementById('btnRunRollout').addEventListener('click', () => {
        if (jsonMode) {
          document.getElementById('btnApplyJson').click();
        } else {
          applyStepEditFromInputs();
        }
        stepCursor = 0.0;
        playing = true;
        document.getElementById('btnPlay').textContent = 'Pause';
      });

      document.getElementById('btnToggleJson').addEventListener('click', (e) => {
        jsonMode = !jsonMode;
        document.getElementById('visualEditorPane').classList.toggle('hidden', jsonMode);
        document.getElementById('rawJsonPane').classList.toggle('hidden', !jsonMode);
        e.target.classList.toggle('active', jsonMode);
        if (jsonMode) syncRawJsonFromState();
      });

      document.getElementById('btnApplyJson').addEventListener('click', () => {
        jsonErrBanner.classList.add('hidden');
        try {
          const parsed = JSON.parse(txtRawJson.value);
          if (!Array.isArray(parsed.steps) || parsed.steps.length === 0) {
            throw new Error('JSON must contain a non-empty steps array.');
          }
          if (parsed.plate_format === 96 || parsed.plate_format === 384) {
            activeProto.plate_format = parsed.plate_format;
            selPlateFmt.value = String(parsed.plate_format);
          }
          if (parsed.reagent_id && REAGENTS[parsed.reagent_id]) {
            reagentId = parsed.reagent_id; selReagent.value = reagentId;
          }
          if (parsed.labware_material && PLATE_MATS[parsed.labware_material]) {
            plateMatId = parsed.labware_material; selPlateMat.value = plateMatId;
          }
          if (parsed.tip_material && TIP_MATS[parsed.tip_material]) {
            tipMatId = parsed.tip_material; selTipMat.value = tipMatId;
          }
          if (typeof parsed.ambient_rh === 'number') {
            const pct = Math.max(20, Math.min(90, Math.round(parsed.ambient_rh * 100)));
            sldRh.value = String(pct); document.getElementById('lblRh').textContent = pct + '%';
          }
          if (typeof parsed.wet_floor_mu === 'number') {
            sldMu.value = String(Math.max(0.12, Math.min(0.85, parsed.wet_floor_mu)));
            document.getElementById('lblMu').textContent = parseFloat(sldMu.value).toFixed(2);
          }
          if (typeof parsed.domain_gap_scale === 'number') {
            domainGapScale = Math.max(0.2, Math.min(2.5, parsed.domain_gap_scale));
            sldGapScale.value = String(domainGapScale);
            document.getElementById('lblGapScale').textContent = domainGapScale.toFixed(1) + '×';
          }
          workingSteps = parsed.steps.map((s, i) => Object.assign({
            step_index: i, op: 'transfer', instrument: 'liquid_handler', source: 'res:1', dest: 'A01',
            volume_ul: 0, conc_scale: 1.0, mix_cycles: 0, target_temp_c: 25.0, duration_s: 4.0,
            rpm_or_rcf: 0, wavelength_nm: 450, pipette_model: 'p300_single_gen2', new_tip: true, sealed: false, note: ''
          }, s, { step_index: i }));
          isUserModified = true;
          selectedEditIdx = Math.min(selectedEditIdx, workingSteps.length - 1);
          stepCursor = 0.0;
          simulateLiveProtocol();
          syncEditorFromStep(selectedEditIdx);
          refreshProtocolMolecules();
        } catch (err) {
          jsonErrBanner.textContent = 'Invalid JSON: ' + err.message;
          jsonErrBanner.classList.remove('hidden');
        }
      });

      document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          activeTab = btn.dataset.tab;
          document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b === btn));
          ['summary', 'molecules', 'trajectories', 'timeline', 'history'].forEach(t => {
            document.getElementById('tab-' + t).classList.toggle('hidden', t !== activeTab);
          });
          if (activeTab === 'history') renderHistoryPanel();
          if (activeTab === 'molecules') { resizeAllMolCanvases(); renderAllMol3D(0); }
        });
      });

      selReagent.addEventListener('change', () => { reagentId = selReagent.value; isUserModified = true; simulateLiveProtocol(); syncRawJsonFromState(); refreshProtocolMolecules(); });
      selPlateMat.addEventListener('change', () => { plateMatId = selPlateMat.value; isUserModified = true; simulateLiveProtocol(); syncRawJsonFromState(); });
      selTipMat.addEventListener('change', () => { tipMatId = selTipMat.value; isUserModified = true; simulateLiveProtocol(); syncRawJsonFromState(); });
      selPlateFmt.addEventListener('change', () => { activeProto.plate_format = parseInt(selPlateFmt.value, 10); isUserModified = true; simulateLiveProtocol(); syncRawJsonFromState(); });

      sldMu.addEventListener('input', () => {
        document.getElementById('lblMu').textContent = parseFloat(sldMu.value).toFixed(2);
        isUserModified = true; simulateLiveProtocol();
      });
      sldRh.addEventListener('input', () => {
        document.getElementById('lblRh').textContent = sldRh.value + '%';
        isUserModified = true; simulateLiveProtocol();
      });
      sldGapScale.addEventListener('input', () => {
        domainGapScale = parseFloat(sldGapScale.value);
        document.getElementById('lblGapScale').textContent = domainGapScale.toFixed(1) + '×';
        isUserModified = true; simulateLiveProtocol();
      });
      chkZvdShield.addEventListener('change', () => { isUserModified = true; simulateLiveProtocol(); });
      chkTwinRepair.addEventListener('change', () => {
        workingSteps = extractInitialSteps(activeProto, chkTwinRepair.checked).map(s => Object.assign({ conc_scale: 1.0 }, s));
        stepCursor = 0.0;
        selectedEditIdx = 0;
        simulateLiveProtocol();
        syncEditorFromStep(0);
        syncRawJsonFromState();
      });
      document.getElementById('btnAutoFix').addEventListener('click', runOneClickTwinJepaRepair);

      document.getElementById('btnAddStep').addEventListener('click', () => {
        const last = workingSteps[workingSteps.length - 1] || { wavelength_nm: 450 };
        const colIdx = (workingSteps.length % 12) + 1;
        const newWell = 'B' + String(colIdx).padStart(2, '0');
        workingSteps.push({
          step_index: workingSteps.length,
          op: 'transfer',
          instrument: 'liquid_handler',
          source: 'res:2',
          dest: newWell,
          volume_ul: 45.0,
          conc_scale: 1.0,
          mix_cycles: 3,
          target_temp_c: 25.0,
          duration_s: 5.0,
          rpm_or_rcf: 0,
          wavelength_nm: last.wavelength_nm || 450,
          pipette_model: 'p300_single_gen2',
          new_tip: true,
          sealed: false,
          note: 'user_added'
        });
        isUserModified = true;
        selectedEditIdx = workingSteps.length - 1;
        stepCursor = selectedEditIdx;
        simulateLiveProtocol();
        syncEditorFromStep(selectedEditIdx);
        syncRawJsonFromState();
      });

      document.getElementById('btnResetProto').addEventListener('click', () => {
        const orig = protocols.find(p => p.protocol_id === activeProto.protocol_id) || activeProto;
        loadProtocol(orig);
      });

      elFamSel.addEventListener('change', () => {
        activeFam = elFamSel.value;
        populateProtocolDropdown();
      });
      elSearch.addEventListener('input', populateProtocolDropdown);
      elProtoSel.addEventListener('change', () => {
        const found = protocols.find(p => p.protocol_id === elProtoSel.value);
        if (found) loadProtocol(found);
      });

      document.getElementById('btnPrevStep').addEventListener('click', () => {
        stepCursor = Math.max(0, Math.floor(stepCursor) - 1);
        selectedEditIdx = Math.floor(stepCursor);
        syncEditorFromStep(selectedEditIdx);
      });
      document.getElementById('btnNextStep').addEventListener('click', () => {
        stepCursor = (Math.floor(stepCursor) + 1) % Math.max(1, workingSteps.length);
        selectedEditIdx = Math.floor(stepCursor);
        syncEditorFromStep(selectedEditIdx);
      });
      document.getElementById('btnPlay').addEventListener('click', (e) => {
        playing = !playing;
        e.target.textContent = playing ? 'Pause' : 'Play';
      });
      document.getElementById('btnRestart').addEventListener('click', () => {
        stepCursor = 0.0; playing = true;
        document.getElementById('btnPlay').textContent = 'Pause';
      });
      document.querySelectorAll('.spd-btn').forEach(b => {
        b.addEventListener('click', () => {
          document.querySelectorAll('.spd-btn').forEach(x => x.classList.remove('active'));
          b.classList.add('active');
          playSpeed = parseFloat(b.dataset.spd);
        });
      });
      document.querySelectorAll('.pmode-btn').forEach(b => {
        b.addEventListener('click', () => {
          document.querySelectorAll('.pmode-btn').forEach(x => x.classList.remove('active'));
          b.classList.add('active');
          plateMode = b.dataset.pmode;
        });
      });
      document.getElementById('btnEstop').addEventListener('click', (e) => {
        estop = !estop;
        e.target.textContent = estop ? 'Clear E-STOP' : 'E-STOP';
      });

      timeScrubber.addEventListener('input', () => {
        const frac = parseFloat(timeScrubber.value) / 1000.0;
        stepCursor = frac * Math.max(0.999, workingSteps.length - 0.001);
      });
      // Camera state & presets
      let camYaw = -0.68, camPitch = 0.56, camDist = 2.25;
      let camTarget = [0.05, 0.0, 0.25];
      let desiredCamTarget = [0.05, 0.0, 0.25], desiredCamDist = 2.25;
      let dragMode = 0, lastMX = 0, lastMY = 0;

      document.querySelectorAll('.cam-btn').forEach(b => {
        b.addEventListener('click', () => {
          document.querySelectorAll('.cam-btn').forEach(x => x.classList.remove('active'));
          b.classList.add('active');
          camPreset = b.dataset.cam;
          if (camPreset === 'overview') { desiredCamTarget = [0.05, 0.0, 0.24]; desiredCamDist = 2.28; camYaw = -0.68; camPitch = 0.56; }
          else if (camPreset === 'deck') { desiredCamTarget = [-0.80, 0.01, 0.32]; desiredCamDist = 0.92; camYaw = -0.55; camPitch = 0.68; }
          else if (camPreset === 'duck') { desiredCamTarget = [0.10, -0.05, 0.22]; desiredCamDist = 1.15; camYaw = -0.82; camPitch = 0.48; }
          else if (camPreset === 'ur5e') { desiredCamTarget = [0.96, 0.00, 0.34]; desiredCamDist = 1.12; camYaw = -0.76; camPitch = 0.54; }
        });
      });

      // Export OpenUSD .usda with current modified protocol steps & materials!
      document.getElementById('btnExportUsd').addEventListener('click', () => {
        const p = activeProto;
        const stepLines = workingSteps.map((s, i) =>
          `        string step_${String(i + 1).padStart(2, '0')} = "${s.op}:${s.instrument}:${s.source}->${s.dest}:${s.volume_ul}uL:${s.target_temp_c}C:${s.duration_s}s"`
        ).join('\n');
        const usda = `#usda 1.0\n(\n    defaultPrim = "World"\n    doc = "Auto-Lab Live Sim-to-Real Digital Twin: ${p.protocol_id}"\n    metersPerUnit = 1.0\n    upAxis = "Z"\n)\n\ndef Xform "World"\n{\n    custom string autolab:protocolId = "${p.protocol_id}"\n    custom string autolab:reagent = "${reagentId}"\n    custom string autolab:plateMaterial = "${plateMatId}"\n    custom string autolab:tipMaterial = "${tipMatId}"\n    custom float autolab:assayZPrime = ${simState.zPrime.toFixed(4)}\n    def Scope "ProtocolSteps"\n    {\n${stepLines}\n    }\n    def PhysicsScene "PhysicsScene"\n    {\n        vector3f physics:gravityDirection = (0, 0, -1)\n        float physics:gravityMagnitude = 9.80665\n    }\n}\n`;
        const blob = new Blob([usda], { type: 'text/plain;charset=utf-8' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = p.protocol_id.replace('/', '_') + '_live_twin.usda';
        a.click();
      });

      // Populate All-55 Modal Table
      const modal = document.getElementById('ledgerModal');
      document.getElementById('btnOpenTable').addEventListener('click', () => modal.classList.remove('hidden'));
      document.getElementById('btnCloseModal').addEventListener('click', () => modal.classList.add('hidden'));
      const tbody = document.getElementById('ledgerTableBody');
      protocols.forEach((p, i) => {
        const tr = document.createElement('tr');
        tr.className = 'hover:bg-slate-800/50 cursor-pointer';
        const vTxt = p.lean_audit.repaired_by_twinjepa ? '<span class="text-amber-300">TWIN-JEPA REPAIRED</span>' : '<span class="text-emerald-400">RULE GO</span>';
        const zCls = p.assay_z_prime < 0.5 ? 'text-rose-400' : 'text-emerald-400';
        const r2Cell = (p.dose_response_r2 === null || p.dose_response_r2 === undefined)
          ? `<span class="text-slate-500" title="${p.dose_response_r2_reason || 'No concentration series'}">null</span>`
          : p.dose_response_r2.toFixed(3);
        tr.innerHTML = `
          <td class="p-2 text-slate-500">${i + 1}</td>
          <td class="p-2 text-slate-100 font-sans font-medium">${p.title} <span class="text-slate-500 text-[11px] mono">(${p.protocol_id})</span></td>
          <td class="p-2 text-slate-400">${p.family}</td>
          <td class="p-2">${p.plate_format}w</td>
          <td class="p-2">${p.num_steps}</td>
          <td class="p-2 ${zCls}">${p.assay_z_prime.toFixed(3)}</td>
          <td class="p-2 text-sky-300">${p.replicate_cv_pct.toFixed(2)}%</td>
          <td class="p-2 text-purple-300">${r2Cell}</td>
          <td class="p-2 text-amber-300">${p.total_evap_loss_pct.toFixed(2)}%</td>
          <td class="p-2">${p.peak_slosh_eta_over_headspace.toFixed(3)}</td>
          <td class="p-2">${vTxt}</td>
        `;
        tr.addEventListener('click', () => { loadProtocol(p); populateProtocolDropdown(); modal.classList.add('hidden'); });
        tbody.appendChild(tr);
      });

      // =========================================================================
      // 5. EXACT ANALYTICAL 6-DoF INVERSE KINEMATICS & STEP-ACCURATE CHOREOGRAPHY
      // =========================================================================
      function minJerk(u) {
        const t = Math.max(0, Math.min(1, u));
        return t * t * t * (10 + t * (-15 + 6 * t));
      }
      function lerp3(a, b, u, archZ = 0) {
        const s = minJerk(u);
        return [
          a[0] + (b[0] - a[0]) * s,
          a[1] + (b[1] - a[1]) * s,
          a[2] + (b[2] - a[2]) * s + archZ * Math.sin(Math.PI * s)
        ];
      }

      // Exact Closed-Form 3R + Base-Yaw + Level-Wrist-Pitch UR5e Inverse Kinematics!
      // Preserves exact link lengths ||elbow - shoulder|| === L1 and ||wrist - elbow|| === L2!
      function solveUR5eIK(shoulderPos, tcpTarget, L1 = 0.27, L2 = 0.25, Ltool = 0.062) {
        const wx = tcpTarget[0], wy = tcpTarget[1], wz = tcpTarget[2] + Ltool;
        const dx = wx - shoulderPos[0], dy = wy - shoulderPos[1], dz = wz - shoulderPos[2];
        const rHoriz = Math.max(1e-4, Math.hypot(dx, dy));
        const yaw = Math.atan2(dy, dx);
        const urx = Math.cos(yaw), ury = Math.sin(yaw);
        const rawD = Math.hypot(rHoriz, dz);
        const dMin = Math.abs(L1 - L2) + 0.005, dMax = (L1 + L2) - 0.005;
        const d = Math.max(dMin, Math.min(dMax, rawD));
        const scale = d / Math.max(1e-5, rawD);
        const rClamped = rHoriz * scale, dzClamped = dz * scale;

        const cosAlpha = Math.max(-1, Math.min(1, (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d)));
        const alpha = Math.acos(cosAlpha);
        const beta = Math.atan2(dzClamped, rClamped);
        const thetaSh = beta + alpha; // Elbow-up industrial configuration

        const elbow = [
          shoulderPos[0] + L1 * Math.cos(thetaSh) * urx,
          shoulderPos[1] + L1 * Math.cos(thetaSh) * ury,
          shoulderPos[2] + L1 * Math.sin(thetaSh)
        ];
        const wrist = [
          shoulderPos[0] + rClamped * urx,
          shoulderPos[1] + rClamped * ury,
          shoulderPos[2] + dzClamped
        ];
        const tcp = [wrist[0], wrist[1], wrist[2] - Ltool];
        const cosEl = Math.max(-1, Math.min(1, (L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2)));
        const j2Deg = (thetaSh * 180 / Math.PI).toFixed(0);
        const j3Deg = (-(Math.PI - Math.acos(cosEl)) * 180 / Math.PI).toFixed(0);
        return { shoulder: shoulderPos, elbow, wrist, tcp, yaw, j1Deg: (yaw * 180 / Math.PI).toFixed(0), j2Deg, j3Deg };
      }

      // Exact Metric Coordinates of Every Station & Deck Slot
      const POS_A_TIPRACK  = [-0.96, -0.17, 0.305];
      const POS_A_TRASH    = [-0.96, +0.16, 0.310];
      const POS_A_NEST     = [-0.825, -0.05, 0.286];
      const POS_A_THERMO   = [-0.66, +0.14, 0.302];
      const POS_A_MAG      = [-0.66, -0.05, 0.294];
      const POS_A_DOCK     = [-0.46, -0.04, 0.295];
      const POS_B_DOCK     = [+0.64, -0.04, 0.295];
      const POS_B_HANDOFF  = [+0.78, -0.02, 0.292];
      const POS_B_INC      = [+0.98,  0.00, 0.306];
      const POS_B_CENT     = [+1.12, -0.21, 0.352];
      const POS_B_WASHER   = [+0.83, -0.17, 0.292];
      const POS_B_READ_IN  = [+1.14, +0.21, 0.306];
      const POS_B_READ_OUT = [+0.95, +0.21, 0.306];

      const UR5E_L_SHOULDER = [0.89, -0.27, 0.39];
      const UR5E_R_SHOULDER = [0.89, +0.27, 0.39];
      const UR5E_L_HOME     = [0.78, -0.14, 0.42];
      const UR5E_R_HOME     = [0.84, +0.18, 0.43];

      function wellOffsetLocal(wellName, fmt) {
        const w = normalizeWell(wellName, fmt);
        const r = Math.max(0, w.charCodeAt(0) - 65);
        const c = Math.max(0, parseInt(w.slice(1), 10) - 1);
        if (fmt === 384) {
          return [-0.052 + (c / 23) * 0.104, -0.034 + (r / 15) * 0.068];
        }
        return [-0.050 + (c / 11) * 0.100, -0.032 + (r / 7) * 0.064];
      }

      function deckLocationXYZ(locStr, platePos, fmt, stepIdx) {
        const s = String(locStr || '').toLowerCase();
        if (s.includes('trash') || s.includes('waste')) return [POS_A_TRASH[0], POS_A_TRASH[1], 0.325];
        if (s.includes('tip')) {
          const tc = stepIdx % 6, tr = Math.floor(stepIdx / 6) % 4;
          return [POS_A_TIPRACK[0] - 0.035 + tc * 0.014, POS_A_TIPRACK[1] - 0.022 + tr * 0.014, 0.312];
        }
        if (s.includes('res') || s.includes('trough') || s.includes('stock') || s.includes('buffer') || s.includes('reagent')) {
          const m = s.match(/(\d)/);
          const ri = m ? Math.max(0, Math.min(3, parseInt(m[1], 10) - 1)) : 0;
          return [-0.870 + ri * 0.030, 0.135, 0.304];
        }
        const [dx, dy] = wellOffsetLocal(locStr, fmt);
        return [platePos[0] + dx, platePos[1] + dy, platePos[2] + 0.016];
      }

      function homePoseForInstrument(inst) {
        if (inst === 'thermocycler' || inst === 'heater_shaker') return POS_A_THERMO;
        if (inst === 'mag_deck') return POS_A_MAG;
        if (inst === 'incubator') return POS_B_INC;
        if (inst === 'centrifuge') return POS_B_CENT;
        if (inst === 'washer') return POS_B_WASHER;
        if (inst === 'plate_reader') return POS_B_READ_IN;
        if (inst === 'ur5e_bimanual') return POS_B_HANDOFF;
        if (inst === 'microduck') return [0.10, -0.14, 0.295];
        return POS_A_NEST;
      }

      // Corridor obstacle-avoiding spline u in [0 (Dock A), 1 (Dock B)]
      function corridorDuckPose(u) {
        const s = Math.max(0, Math.min(1, u));
        const x = POS_A_DOCK[0] + s * (POS_B_DOCK[0] - POS_A_DOCK[0]);
        const y = -0.04 - 0.145 * Math.sin(Math.PI * s); // Smooth curve bypassing wet spill & cart!
        const dx = (POS_B_DOCK[0] - POS_A_DOCK[0]);
        const dy = -0.145 * Math.PI * Math.cos(Math.PI * s);
        return { x, y, yaw: Math.atan2(dy, dx), distWalked: s * 1.18 };
      }

      // Compute exact 100% deterministic multi-robot state for (snap, subFrac in [0, 1])!
      function computeChoreography(snap, subFrac) {
        const st = snap.step;
        const fmt = activeProto.plate_format;
        const prevHome = homePoseForInstrument(snap.prevInst);
        const curHome = homePoseForInstrument(st.instrument);

        let platePos = curHome.slice();
        let plateYaw = 0.0;
        let carrierLabel = 'OT-Flex Slot 3';
        let subText = '';
        let kinText = '';
        let activeEye = 'Eye: OT-Flex Wrist';

        // Gantry state
        let gantryPos = [-0.82, 0.02, 0.44];
        let plungerFrac = 0.0; // 0=down/empty, 1=drawn/full
        let tipAttached = snap.preHasTip;
        let tipDirty = snap.preTipDirty;
        let tipFillFrac = 0.0;
        let dispenseJet = false;
        let arcFrom = null, arcTo = null, highlightWell = null;
        let wellBlend = 0.0; // 0 = preSnap volumes, 1 = postSnap volumes

        // Module mechanical states
        let aThermoLidDeg = 0.0;
        let bIncDoorDeg = 0.0;
        let bCentLidDeg = 0.0;
        let bCentSpinRad = 0.0;
        let bWasherHeadZ = 0.055;
        let bReaderDrawerOut = 0.0; // 0=inside, 1=slid out
        let bReaderScanActive = false;
        let bReaderScanFrac = 0.0;

        // Microduck state (parked alertly at Dock A or Dock B when not walking)
        let duckPose = snap.curGroup === 'B'
          ? { x: POS_B_DOCK[0], y: POS_B_DOCK[1], yaw: 0.0, walkPhase: 0.0, carrying: false }
          : { x: POS_A_DOCK[0], y: POS_A_DOCK[1], yaw: 0.0, walkPhase: 0.0, carrying: false };

        // Dual-UR5e TCP targets + jaw states
        let ur5eLTcp = UR5E_L_HOME.slice(), ur5eLGrip = false;
        let ur5eRTcp = UR5E_R_HOME.slice(), ur5eRGrip = false;

        // --- CASE A: Inter-Station Transfer Phase (A -> B, B -> A, or explicit Microduck / UR5e step) ---
        let opFrac = subFrac;
        if (st.instrument === 'microduck') {
          activeEye = 'Eye: Microduck RGB-D';
          const cp = corridorDuckPose(subFrac);
          duckPose = { x: cp.x, y: cp.y, yaw: cp.yaw, walkPhase: cp.distWalked * 28.0, carrying: true };
          platePos = [cp.x - Math.cos(cp.yaw) * 0.02, cp.y - Math.sin(cp.yaw) * 0.02, 0.298];
          plateYaw = cp.yaw;
          carrierLabel = '14-DoF Microduck Cradle';
          subText = `▶ Microduck Bipedal Walk: Dock A → Dock B (${Math.round(subFrac * 100)}%, bypassing wet spill μ=${sldMu.value})`;
          kinText = `Microduck Pose: [${cp.x.toFixed(2)}, ${cp.y.toFixed(2)}] m · Gait Phase ${(duckPose.walkPhase % 6.28).toFixed(2)} rad`;
          ur5eLTcp = lerp3(UR5E_L_HOME, [POS_B_DOCK[0] + 0.04, POS_B_DOCK[1], 0.38], subFrac);
          wellBlend = 1.0;
        } else if (st.instrument === 'ur5e_bimanual') {
          activeEye = 'Eye: Station-B Overhead';
          duckPose = { x: POS_B_DOCK[0], y: POS_B_DOCK[1], yaw: 0.0, walkPhase: 0.0, carrying: subFrac < 0.25 };
          if (subFrac < 0.25) {
            const u = subFrac / 0.25;
            ur5eLTcp = lerp3(UR5E_L_HOME, [POS_B_DOCK[0], POS_B_DOCK[1], 0.302], u, 0.05);
            platePos = [POS_B_DOCK[0], POS_B_DOCK[1], 0.298];
            subText = '▶ Left UR5e IK Approach: Descending onto Microduck dorsal cradle';
          } else if (subFrac < 0.78) {
            const u = (subFrac - 0.25) / 0.53;
            ur5eLGrip = true;
            ur5eLTcp = lerp3([POS_B_DOCK[0], POS_B_DOCK[1], 0.302], POS_B_HANDOFF, u, 0.11);
            ur5eRTcp = lerp3(UR5E_R_HOME, [POS_B_HANDOFF[0] + 0.06, POS_B_HANDOFF[1] + 0.05, 0.35], u, 0.04);
            platePos = [ur5eLTcp[0], ur5eLTcp[1], ur5eLTcp[2] - 0.008];
            subText = '▶ Dual-UR5e ZVD Handoff: Level-wrist parabolic transfer (0° tilt)';
          } else {
            const u = (subFrac - 0.78) / 0.22;
            ur5eLTcp = lerp3(POS_B_HANDOFF, UR5E_L_HOME, u, 0.04);
            ur5eRTcp = lerp3([POS_B_HANDOFF[0] + 0.06, POS_B_HANDOFF[1] + 0.05, 0.35], UR5E_R_HOME, u);
            platePos = POS_B_HANDOFF.slice();
            subText = '▶ Dual-UR5e Seated Labware on Station-B Deck & Retracting';
          }
          carrierLabel = ur5eLGrip ? 'Left UR5e Robotiq Gripper' : 'Station-B Handoff Nest';
          wellBlend = 1.0;
        } else {
          // Check if an automatic physical courier/arm transfer is needed before executing `st`!
          if (snap.prevStationGroup === 'A' && snap.curGroup === 'B') {
            if (subFrac < 0.26) {
              // Microduck walks plate from Station A Dock to Station B Dock!
              activeEye = 'Eye: Microduck RGB-D';
              const u = subFrac / 0.26;
              const cp = corridorDuckPose(u);
              duckPose = { x: cp.x, y: cp.y, yaw: cp.yaw, walkPhase: cp.distWalked * 28.0, carrying: true };
              platePos = [cp.x, cp.y, 0.298];
              plateYaw = cp.yaw;
              carrierLabel = '14-DoF Microduck Courier';
              subText = `▶ Inter-Station Transfer (1/2): Microduck walking plate Station A → Station B (${Math.round(u * 100)}%)`;
              kinText = `Microduck Walk: [${cp.x.toFixed(2)}, ${cp.y.toFixed(2)}] m · ToF Obstacle Clear`;
              opFrac = -1; // still transferring
            } else if (subFrac < 0.48) {
              // Left UR5e picks plate off Microduck & Right UR5e opens target door/lid/drawer!
              activeEye = 'Eye: Station-B Overhead';
              const u = (subFrac - 0.26) / 0.22;
              duckPose = { x: POS_B_DOCK[0], y: POS_B_DOCK[1], yaw: 0.0, walkPhase: 0.0, carrying: false };
              const loadTarget = st.instrument === 'plate_reader' ? POS_B_READ_OUT : curHome;
              if (st.instrument === 'incubator') { bIncDoorDeg = 78.0; ur5eRTcp = [0.83, 0.13, 0.37]; ur5eRGrip = true; }
              if (st.instrument === 'centrifuge') { bCentLidDeg = 74.0; ur5eRTcp = [1.14, -0.11, 0.48]; ur5eRGrip = true; }
              if (st.instrument === 'plate_reader') { bReaderDrawerOut = 1.0; }
              ur5eLGrip = true;
              ur5eLTcp = lerp3([POS_B_DOCK[0], POS_B_DOCK[1], 0.302], [loadTarget[0], loadTarget[1], loadTarget[2] + 0.008], u, 0.10);
              platePos = [ur5eLTcp[0], ur5eLTcp[1], ur5eLTcp[2] - 0.008];
              carrierLabel = 'Left UR5e Gripper (IK Active)';
              subText = `▶ Inter-Station Transfer (2/2): Left UR5e loading plate into ${st.instrument}`;
              opFrac = -1;
            } else {
              opFrac = (subFrac - 0.48) / 0.52;
            }
          } else if (snap.prevStationGroup === 'B' && snap.curGroup === 'A') {
            if (subFrac < 0.18) {
              activeEye = 'Eye: Station-B Overhead';
              const u = subFrac / 0.18;
              ur5eLGrip = true;
              ur5eLTcp = lerp3([prevHome[0], prevHome[1], prevHome[2] + 0.008], [POS_B_DOCK[0], POS_B_DOCK[1], 0.302], u, 0.09);
              platePos = [ur5eLTcp[0], ur5eLTcp[1], ur5eLTcp[2] - 0.008];
              carrierLabel = 'Left UR5e Unloading to Microduck';
              subText = '▶ Return Transfer (1/2): Left UR5e placing plate onto Microduck cradle';
              opFrac = -1;
            } else if (subFrac < 0.40) {
              activeEye = 'Eye: Microduck RGB-D';
              const u = 1.0 - (subFrac - 0.18) / 0.22;
              const cp = corridorDuckPose(u);
              duckPose = { x: cp.x, y: cp.y, yaw: cp.yaw + Math.PI, walkPhase: (1 - u) * 32.0, carrying: true };
              platePos = [cp.x, cp.y, 0.298];
              plateYaw = cp.yaw;
              carrierLabel = '14-DoF Microduck Returning';
              subText = '▶ Return Transfer (2/2): Microduck returning plate Station B → OT-Flex Deck';
              opFrac = -1;
            } else {
              opFrac = (subFrac - 0.40) / 0.60;
            }
          } else if (snap.prevStationGroup === 'B' && snap.curGroup === 'B' && snap.prevInst !== st.instrument) {
            if (subFrac < 0.32) {
              activeEye = 'Eye: Station-B Overhead';
              const u = subFrac / 0.32;
              const fromP = snap.prevInst === 'plate_reader' ? POS_B_READ_OUT : prevHome;
              const toP = st.instrument === 'plate_reader' ? POS_B_READ_OUT : curHome;
              if (st.instrument === 'incubator' || snap.prevInst === 'incubator') { bIncDoorDeg = 78.0; ur5eRTcp = [0.83, 0.13, 0.37]; }
              if (st.instrument === 'centrifuge' || snap.prevInst === 'centrifuge') { bCentLidDeg = 74.0; ur5eRTcp = [1.14, -0.11, 0.48]; }
              if (st.instrument === 'plate_reader' || snap.prevInst === 'plate_reader') { bReaderDrawerOut = 1.0; }
              ur5eLGrip = true;
              ur5eLTcp = lerp3([fromP[0], fromP[1], fromP[2] + 0.008], [toP[0], toP[1], toP[2] + 0.008], u, 0.09);
              platePos = [ur5eLTcp[0], ur5eLTcp[1], ur5eLTcp[2] - 0.008];
              carrierLabel = 'Left UR5e Station-B Transfer';
              subText = `▶ Left UR5e IK Transfer: ${snap.prevInst} → ${st.instrument}`;
              opFrac = -1;
            } else {
              opFrac = (subFrac - 0.32) / 0.68;
            }
          }

          // --- CASE B: Execute the Actual Instrument Operation over `opFrac in [0, 1]` ---
          if (opFrac >= 0) {
            // 1. Station A Pipetting Operations
            if (['liquid_handler', 'liquid_handler_p20', 'positive_displacement', 'chemputer'].includes(st.instrument)) {
              activeEye = 'Eye: OT-Flex Wrist';
              platePos = POS_A_NEST.slice();
              carrierLabel = 'OT-Flex Deck Slot 3';
              const srcXYZ = deckLocationXYZ(st.source, platePos, fmt, snap.idx);
              const dstXYZ = deckLocationXYZ(st.dest, platePos, fmt, snap.idx);
              const zSafe = 0.405;

              if (st.op === 'drop_tip') {
                const trXYZ = [POS_A_TRASH[0], POS_A_TRASH[1], 0.33];
                gantryPos = opFrac < 0.65 ? lerp3([-0.82, 0.0, zSafe], trXYZ, opFrac / 0.65, 0.03) : lerp3(trXYZ, [trXYZ[0], trXYZ[1], zSafe], (opFrac - 0.65) / 0.35);
                tipAttached = opFrac < 0.65;
                subText = `▶ OT-Flex Tip Eject: Dropping used tip into Slot 12 Biohazard Chute`;
              } else if (st.op === 'pick_up_tip') {
                const tpXYZ = deckLocationXYZ('tiprack', platePos, fmt, snap.idx);
                if (opFrac < 0.5) gantryPos = lerp3([-0.88, 0.05, zSafe], [tpXYZ[0], tpXYZ[1], zSafe], opFrac / 0.5);
                else if (opFrac < 0.78) gantryPos = lerp3([tpXYZ[0], tpXYZ[1], zSafe], tpXYZ, (opFrac - 0.5) / 0.28);
                else gantryPos = lerp3(tpXYZ, [tpXYZ[0], tpXYZ[1], zSafe], (opFrac - 0.78) / 0.22);
                tipAttached = opFrac >= 0.72;
                tipDirty = false;
                subText = `▶ OT-Flex Tip Pickup: Seating fresh tip #${snap.idx + 1} from Slot 1 Rack`;
              } else if (st.op === 'mix') {
                highlightWell = normalizeWell(st.dest, fmt);
                tipAttached = true;
                if (opFrac < 0.22) {
                  gantryPos = lerp3([-0.82, 0.02, zSafe], [dstXYZ[0], dstXYZ[1], dstXYZ[2]], opFrac / 0.22, 0.03);
                  subText = `▶ Gantry Approach: Moving to Well ${highlightWell} for convective mixing`;
                } else if (opFrac < 0.85) {
                  const u = (opFrac - 0.22) / 0.63;
                  const cyc = Math.max(2, st.mix_cycles || 4);
                  const osc = 0.5 - 0.5 * Math.cos(u * cyc * Math.PI * 2);
                  gantryPos = [dstXYZ[0], dstXYZ[1], dstXYZ[2] + osc * 0.012];
                  plungerFrac = osc;
                  tipFillFrac = osc * 0.75;
                  wellBlend = u;
                  subText = `▶ Convective Jet Mixing: Stroke ${Math.min(cyc, Math.floor(u * cyc) + 1)}/${cyc} inside Well ${highlightWell}`;
                } else {
                  gantryPos = lerp3(dstXYZ, [dstXYZ[0], dstXYZ[1], zSafe], (opFrac - 0.85) / 0.15);
                  wellBlend = 1.0;
                  subText = `▶ Mix Complete: Retracting Z from Well ${highlightWell}`;
                }
              } else if (st.op === 'aspirate') {
                tipAttached = true;
                if (opFrac < 0.35) {
                  gantryPos = lerp3([-0.85, -0.02, zSafe], [srcXYZ[0], srcXYZ[1], zSafe], opFrac / 0.35);
                  subText = `▶ Gantry Traverse: Moving to source ${st.source}`;
                } else if (opFrac < 0.75) {
                  const u = (opFrac - 0.35) / 0.40;
                  gantryPos = [srcXYZ[0], srcXYZ[1], zSafe - Math.sin(u * Math.PI) * (zSafe - srcXYZ[2])];
                  plungerFrac = u; tipFillFrac = u; wellBlend = u;
                  subText = `▶ Source Aspiration: Drawing ${snap.deliveredUl.toFixed(1)} µL from ${st.source}`;
                } else {
                  gantryPos = [srcXYZ[0], srcXYZ[1], zSafe];
                  plungerFrac = 1.0; tipFillFrac = 1.0; wellBlend = 1.0;
                  subText = `▶ Aspiration Complete: Holding ${snap.deliveredUl.toFixed(1)} µL in tip`;
                }
              } else if (st.op === 'dispense') {
                highlightWell = normalizeWell(st.dest, fmt);
                tipAttached = true; tipFillFrac = 1.0;
                if (opFrac < 0.35) {
                  gantryPos = lerp3([-0.84, 0.10, zSafe], [dstXYZ[0], dstXYZ[1], zSafe], opFrac / 0.35);
                  subText = `▶ Gantry Traverse: Moving to target Well ${highlightWell}`;
                } else if (opFrac < 0.82) {
                  const u = (opFrac - 0.35) / 0.47;
                  gantryPos = [dstXYZ[0], dstXYZ[1], u < 0.3 ? (zSafe - (u / 0.3) * (zSafe - dstXYZ[2])) : dstXYZ[2]];
                  dispenseJet = u >= 0.25 && u <= 0.90;
                  tipFillFrac = Math.max(0, 1.0 - u);
                  plungerFrac = tipFillFrac;
                  wellBlend = minJerk(u);
                  subText = `▶ Dispensing into Well ${highlightWell}: ${ (snap.deliveredUl * wellBlend).toFixed(1) } / ${snap.deliveredUl.toFixed(1)} µL`;
                } else {
                  gantryPos = lerp3(dstXYZ, [dstXYZ[0], dstXYZ[1], zSafe], (opFrac - 0.82) / 0.18);
                  tipFillFrac = 0; wellBlend = 1.0;
                  subText = `▶ Dispense Complete: Retracting Z from Well ${highlightWell}`;
                }
              } else {
                // Full 6-Subphase `transfer` / `quench` (Tip Swap -> Source -> Aspirate -> Arch Traverse -> Dispense -> Mix/Retract)
                highlightWell = normalizeWell(st.dest, fmt);
                arcFrom = srcXYZ; arcTo = dstXYZ;
                const tpXYZ = deckLocationXYZ('tiprack', platePos, fmt, snap.idx);
                if (st.new_tip && opFrac < 0.18) {
                  const u = opFrac / 0.18;
                  if (snap.preHasTip && u < 0.45) {
                    const u1 = u / 0.45;
                    gantryPos = lerp3([-0.84, 0.0, zSafe], [POS_A_TRASH[0], POS_A_TRASH[1], 0.34], u1);
                    tipAttached = u1 < 0.85;
                    subText = `▶ [1/6] Tip Eject: Dropping prior tip at Slot 12 Trash`;
                  } else {
                    const u2 = snap.preHasTip ? (u - 0.45) / 0.55 : u;
                    const zDip = zSafe - Math.sin(u2 * Math.PI) * (zSafe - tpXYZ[2]);
                    gantryPos = [tpXYZ[0], tpXYZ[1], zDip];
                    tipAttached = u2 >= 0.5; tipDirty = false;
                    subText = `▶ [1/6] Fresh Tip Pickup: Slot 1 Rack → Nozzle seated`;
                  }
                } else if (opFrac < 0.32) {
                  const u = (opFrac - (st.new_tip ? 0.18 : 0.0)) / (st.new_tip ? 0.14 : 0.32);
                  tipAttached = true;
                  const startP = st.new_tip ? [tpXYZ[0], tpXYZ[1], zSafe] : [-0.82, 0.02, zSafe];
                  gantryPos = lerp3(startP, [srcXYZ[0], srcXYZ[1], zSafe], u);
                  subText = `▶ [2/6] XY Traverse to Source: ${st.source} [${srcXYZ[0].toFixed(3)}, ${srcXYZ[1].toFixed(3)}] m`;
                } else if (opFrac < 0.50) {
                  const u = (opFrac - 0.32) / 0.18;
                  tipAttached = true;
                  gantryPos = [srcXYZ[0], srcXYZ[1], zSafe - Math.sin(u * Math.PI) * (zSafe - srcXYZ[2])];
                  plungerFrac = u; tipFillFrac = u;
                  subText = `▶ [3/6] Source Plunge & Aspirate: Drawing ${snap.deliveredUl.toFixed(1)} µL ${REAGENTS[reagentId].label} from ${st.source}`;
                } else if (opFrac < 0.68) {
                  const u = (opFrac - 0.50) / 0.18;
                  tipAttached = true; plungerFrac = 1.0; tipFillFrac = 1.0;
                  gantryPos = lerp3([srcXYZ[0], srcXYZ[1], zSafe], [dstXYZ[0], dstXYZ[1], zSafe], u, 0.035);
                  subText = `▶ [4/6] Arched XY Traverse: ${st.source} → Target Well ${highlightWell}`;
                } else if (opFrac < 0.88) {
                  const u = (opFrac - 0.68) / 0.20;
                  tipAttached = true;
                  gantryPos = [dstXYZ[0], dstXYZ[1], u < 0.25 ? (zSafe - (u / 0.25) * (zSafe - dstXYZ[2])) : dstXYZ[2]];
                  dispenseJet = u >= 0.22 && u <= 0.92;
                  tipFillFrac = Math.max(0, 1.0 - u);
                  plungerFrac = tipFillFrac;
                  wellBlend = minJerk(u);
                  subText = `▶ [5/6] Plunge & Dispense → Well ${highlightWell}: ${(snap.deliveredUl * wellBlend).toFixed(1)} / ${snap.deliveredUl.toFixed(1)} µL`;
                } else {
                  const u = (opFrac - 0.88) / 0.12;
                  tipAttached = true; wellBlend = 1.0;
                  if (st.mix_cycles > 0 && u < 0.65) {
                    const osc = Math.sin((u / 0.65) * Math.PI * 4) * 0.008;
                    gantryPos = [dstXYZ[0], dstXYZ[1], dstXYZ[2] + Math.abs(osc)];
                    subText = `▶ [6/6] Post-Dispense Jet Homogenization (${st.mix_cycles} strokes) in Well ${highlightWell}`;
                  } else {
                    gantryPos = lerp3(dstXYZ, [dstXYZ[0], dstXYZ[1], zSafe], u);
                    subText = `▶ [6/6] Z Retract Safe Clearance from Well ${highlightWell}`;
                  }
                }
              }
              kinText = `OT-Flex Gantry XYZ: [${gantryPos[0].toFixed(3)}, ${gantryPos[1].toFixed(3)}, ${gantryPos[2].toFixed(3)}] m · Plunger ${Math.round(plungerFrac * 100)}%`;
            }

            // 2. Station A On-Deck Thermocycler / Heater-Shaker / Mag-Deck
            else if (st.instrument === 'thermocycler' || st.instrument === 'heater_shaker') {
              activeEye = 'Eye: OT-Flex Deck';
              const shakeX = st.instrument === 'heater_shaker' ? Math.sin(opFrac * 45) * 0.0035 : 0;
              const shakeY = st.instrument === 'heater_shaker' ? Math.cos(opFrac * 45) * 0.0035 : 0;
              if (opFrac < 0.15) {
                aThermoLidDeg = 76.0;
                platePos = lerp3(POS_A_NEST, POS_A_THERMO, opFrac / 0.15, 0.04);
                subText = `▶ Flex Gripper Loading Plate into Slot 4 ${st.instrument}`;
              } else if (opFrac < 0.88) {
                const u = (opFrac - 0.15) / 0.73;
                aThermoLidDeg = st.instrument === 'thermocycler' ? 0.0 : 76.0;
                platePos = [POS_A_THERMO[0] + shakeX, POS_A_THERMO[1] + shakeY, POS_A_THERMO[2]];
                wellBlend = u;
                const elapsed = formatDuration(u * st.duration_s);
                subText = `▶ ⏱ Thermal Time-Lapse (${elapsed} / ${formatDuration(st.duration_s)}): Setpoint ${st.target_temp_c}°C · X=${(snap.convEnd * 100 * (0.4 + 0.6 * u)).toFixed(1)}%`;
              } else {
                aThermoLidDeg = 76.0 * ((opFrac - 0.88) / 0.12);
                platePos = POS_A_THERMO.slice();
                wellBlend = 1.0;
                subText = `▶ Opening Heated Lid · Thermal Hold Complete`;
              }
              carrierLabel = st.instrument === 'thermocycler' ? 'Slot 4 Sealed Peltier PCR' : 'Slot 4 Orbital Heater-Shaker';
              kinText = `Peltier Block: ${st.target_temp_c.toFixed(1)}°C · Lid ${aThermoLidDeg.toFixed(0)}° · Sealed=${st.sealed || st.instrument === 'thermocycler'}`;
            } else if (st.instrument === 'mag_deck') {
              activeEye = 'Eye: OT-Flex Deck';
              platePos = opFrac < 0.2 ? lerp3(POS_A_NEST, POS_A_MAG, opFrac / 0.2, 0.03) : POS_A_MAG.slice();
              wellBlend = opFrac;
              carrierLabel = 'Slot 5 Magnetic Bead Ring';
              subText = `▶ Magnetic Ring Engaged: Pelleting SPRI paramag beads (${formatDuration(opFrac * st.duration_s)})`;
              kinText = `Neodymium Array Z: +14.2 mm Engaged · Supernatant Clearing`;
            }

            // 3. Station B Instruments (Driven by Left & Right 6-DoF UR5e IK!)
            else if (st.instrument === 'incubator') {
              activeEye = 'Eye: Station-B Overhead';
              platePos = POS_B_INC.slice();
              carrierLabel = 'Station-B Peltier Incubator';
              if (opFrac < 0.14) {
                bIncDoorDeg = 78.0 * (1.0 - opFrac / 0.14);
                ur5eRTcp = lerp3([0.83, 0.13, 0.37], [0.85, 0.08, 0.37], opFrac / 0.14);
                ur5eLTcp = UR5E_L_HOME.slice();
                subText = `▶ Right UR5e Closing Acrylic Incubator Chamber Door`;
              } else if (opFrac < 0.88) {
                const u = (opFrac - 0.14) / 0.74;
                bIncDoorDeg = 0.0;
                wellBlend = u;
                subText = `▶ ⏱ Incubating (${formatDuration(u * st.duration_s)} / ${formatDuration(st.duration_s)}) @ ${st.target_temp_c}°C · Conversion ${(snap.convEnd * 100).toFixed(1)}%`;
              } else {
                const u = (opFrac - 0.88) / 0.12;
                bIncDoorDeg = 78.0 * u;
                ur5eRTcp = lerp3(UR5E_R_HOME, [0.83, 0.13, 0.37], u);
                wellBlend = 1.0;
                subText = `▶ Right UR5e Opening Incubator Door for Retrieval`;
              }
            } else if (st.instrument === 'centrifuge') {
              activeEye = 'Eye: Station-B Overhead';
              platePos = POS_B_CENT.slice();
              carrierLabel = 'Station-B Centrifuge Rotor';
              if (opFrac < 0.15) {
                bCentLidDeg = 74.0 * (1.0 - opFrac / 0.15);
                ur5eRTcp = lerp3([1.14, -0.11, 0.48], [1.10, -0.12, 0.42], opFrac / 0.15);
                subText = `▶ Right UR5e Closing & Latching Centrifuge Safety Lid`;
              } else if (opFrac < 0.86) {
                const u = (opFrac - 0.15) / 0.71;
                bCentLidDeg = 0.0;
                bCentSpinRad = u * 95.0;
                wellBlend = u;
                const rpm = st.rpm_or_rcf > 0 ? st.rpm_or_rcf : 3200;
                subText = `▶ High-Speed Centrifugation: Rotor locked @ ${rpm} RCF (${formatDuration(u * st.duration_s)})`;
              } else {
                const u = (opFrac - 0.86) / 0.14;
                bCentLidDeg = 74.0 * u;
                ur5eRTcp = lerp3(UR5E_R_HOME, [1.14, -0.11, 0.48], u);
                wellBlend = 1.0;
                subText = `▶ Rotor Decelerated to 0 RPM · Right UR5e Unlatching Lid`;
              }
            } else if (st.instrument === 'washer') {
              activeEye = 'Eye: Station-B Overhead';
              platePos = POS_B_WASHER.slice();
              carrierLabel = 'Station-B 8-Ch Plate Washer';
              const cyc = 3;
              const osc = 0.5 - 0.5 * Math.cos(opFrac * cyc * Math.PI * 2);
              bWasherHeadZ = 0.048 - osc * 0.032;
              wellBlend = opFrac;
              subText = `▶ 8-Channel Manifold Wash Cycle ${Math.min(cyc, Math.floor(opFrac * cyc) + 1)}/${cyc}: Aspirate unbound + PBS dispense`;
            } else if (st.instrument === 'plate_reader') {
              activeEye = 'Eye: Station-B Overhead';
              carrierLabel = 'Spectro Plate Reader Tray';
              wellBlend = 1.0;
              if (opFrac < 0.20) {
                bReaderDrawerOut = 1.0 - (opFrac / 0.20);
                platePos = lerp3(POS_B_READ_OUT, POS_B_READ_IN, opFrac / 0.20);
                subText = `▶ Motorized Reader Tray Retracting into Dark Optical Chamber`;
              } else if (opFrac < 0.82) {
                bReaderDrawerOut = 0.0;
                platePos = POS_B_READ_IN.slice();
                bReaderScanActive = true;
                bReaderScanFrac = (opFrac - 0.20) / 0.62;
                subText = `▶ Optical Scan (${st.wavelength_nm || activeProto.wavelength_nm} nm ${activeProto.readout_unit}): Scanning Column ${Math.min(12, Math.floor(bReaderScanFrac * 12) + 1)}/12`;
              } else {
                const u = (opFrac - 0.82) / 0.18;
                bReaderDrawerOut = u;
                platePos = lerp3(POS_B_READ_IN, POS_B_READ_OUT, u);
                subText = `▶ Optical Read Locked (Z'=${simState.zPrime.toFixed(3)}) · Ejecting Sample Tray`;
              }
            }
          }
        }

        // Solve exact 6-DoF analytical IK for Left & Right UR5e arms every single frame!
        const ikL = solveUR5eIK(UR5E_L_SHOULDER, ur5eLTcp);
        const ikR = solveUR5eIK(UR5E_R_SHOULDER, ur5eRTcp);
        if (!kinText) {
          kinText = `Left UR5e TCP [${ikL.tcp[0].toFixed(2)},${ikL.tcp[1].toFixed(2)},${ikL.tcp[2].toFixed(2)}]m (J1=${ikL.j1Deg}° J2=${ikL.j2Deg}° J3=${ikL.j3Deg}°)`;
        }

        // Auto-Track camera gently follows active station
        if (camPreset === 'auto') {
          if (activeEye.includes('Microduck')) { desiredCamTarget = [duckPose.x * 0.7, duckPose.y * 0.5, 0.24]; desiredCamDist = 1.65; }
          else if (activeEye.includes('Station-B')) { desiredCamTarget = [0.88, 0.0, 0.30]; desiredCamDist = 1.48; }
          else { desiredCamTarget = [-0.76, 0.01, 0.30]; desiredCamDist = 1.32; }
        }

        return {
          platePos, plateYaw, carrierLabel, subText, kinText, activeEye,
          gantryPos, plungerFrac, tipAttached, tipDirty, tipFillFrac, dispenseJet,
          arcFrom, arcTo, highlightWell, wellBlend,
          aThermoLidDeg, bIncDoorDeg, bCentLidDeg, bCentSpinRad, bWasherHeadZ,
          bReaderDrawerOut, bReaderScanActive, bReaderScanFrac,
          duckPose, ikL, ur5eLGrip, ikR, ur5eRGrip
        };
      }

      // =========================================================================
      // 6. PURE NATIVE WEBGL2 COOK-TORRANCE GGX PBR 3D RENDERER
      // =========================================================================
      const glCanvas = document.getElementById('glCanvas');
      const gl = glCanvas.getContext('webgl2', { antialias: true, alpha: false });

      glCanvas.addEventListener('mousedown', (e) => {
        dragMode = e.button === 2 ? 2 : 1;
        lastMX = e.clientX; lastMY = e.clientY;
      });
      glCanvas.addEventListener('contextmenu', e => e.preventDefault());
      window.addEventListener('mouseup', () => { dragMode = 0; });
      window.addEventListener('mousemove', (e) => {
        if (!dragMode) return;
        const dx = e.clientX - lastMX, dy = e.clientY - lastMY;
        lastMX = e.clientX; lastMY = e.clientY;
        if (dragMode === 1) {
          camYaw -= dx * 0.007;
          camPitch = Math.max(0.14, Math.min(1.38, camPitch + dy * 0.006));
        } else {
          if (camPreset === 'auto') {
            camPreset = 'overview';
            document.querySelectorAll('.cam-btn').forEach(x => x.classList.toggle('active', x.dataset.cam === 'overview'));
          }
          desiredCamTarget[0] -= Math.sin(camYaw) * dx * 0.0025;
          desiredCamTarget[1] += Math.cos(camYaw) * dx * 0.0025;
          desiredCamTarget[2] += dy * 0.0025;
        }
      });
      glCanvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        desiredCamDist = Math.max(0.55, Math.min(4.6, desiredCamDist * (1.0 + e.deltaY * 0.0009)));
      }, { passive: false });

      const vsSource = `#version 300 es
      layout(location=0) in vec3 aPos;
      layout(location=1) in vec3 aNorm;
      uniform mat4 uViewProj;
      uniform mat4 uModel;
      out vec3 vWorldPos;
      out vec3 vNormal;
      void main() {
        vec4 wp = uModel * vec4(aPos, 1.0);
        vWorldPos = wp.xyz;
        vNormal = mat3(uModel) * aNorm;
        gl_Position = uViewProj * wp;
      }`;

      const fsSource = `#version 300 es
      precision highp float;
      in vec3 vWorldPos;
      in vec3 vNormal;
      uniform vec3 uCamPos;
      uniform vec3 uBaseColor;
      uniform float uRoughness;
      uniform float uMetallic;
      uniform float uAlpha;
      uniform int uIsFloor;
      out vec4 fragColor;
      const float PI = 3.14159265359;
      float distGGX(vec3 N, vec3 H, float rough) {
        float a = rough * rough; float a2 = a * a;
        float NdotH = max(dot(N, H), 0.0);
        float d = (NdotH * NdotH * (a2 - 1.0) + 1.0);
        return a2 / max(PI * d * d, 1e-5);
      }
      float geomSchlick(float NdotV, float rough) {
        float r = rough + 1.0; float k = (r * r) / 8.0;
        return NdotV / (NdotV * (1.0 - k) + k);
      }
      vec3 fresnelSchlick(float cosT, vec3 F0) {
        return F0 + (1.0 - F0) * pow(clamp(1.0 - cosT, 0.0, 1.0), 5.0);
      }
      void main() {
        vec3 N = normalize(vNormal);
        vec3 V = normalize(uCamPos - vWorldPos);
        vec3 base = uBaseColor;
        float rough = clamp(uRoughness, 0.05, 0.98);
        float metal = clamp(uMetallic, 0.0, 1.0);
        if (uIsFloor == 1) {
          vec2 g1 = abs(fract(vWorldPos.xy * 4.0 - 0.5) - 0.5) / fwidth(vWorldPos.xy * 4.0);
          float gridFactor = 1.0 - min(min(g1.x, g1.y), 1.0);
          base = mix(vec3(0.08, 0.105, 0.155), vec3(0.15, 0.21, 0.31), gridFactor * 0.65);
          float aoA = smoothstep(0.05, 0.55, length(vWorldPos.xy - vec2(-0.82, 0.0)));
          float aoB = smoothstep(0.05, 0.60, length(vWorldPos.xy - vec2(1.00, 0.0)));
          base *= (0.72 + 0.28 * min(aoA, aoB));
        }
        vec3 F0 = mix(vec3(0.04), base, metal);
        vec3 lightsDir[2];
        lightsDir[0] = normalize(vec3(0.55, -0.65, 1.15));
        lightsDir[1] = normalize(vec3(-0.75, 0.55, 0.70));
        vec3 lightsCol[2];
        lightsCol[0] = vec3(2.55, 2.48, 2.40);
        lightsCol[1] = vec3(0.95, 1.28, 1.70);
        vec3 Lo = vec3(0.0);
        for (int i = 0; i < 2; i++) {
          vec3 L = lightsDir[i]; vec3 H = normalize(V + L);
          float NdotL = max(dot(N, L), 0.0); float NdotV = max(dot(N, V), 0.001);
          float D = distGGX(N, H, rough);
          float G = geomSchlick(NdotV, rough) * geomSchlick(NdotL, rough);
          vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
          vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
          vec3 kD = (vec3(1.0) - F) * (1.0 - metal);
          Lo += (kD * base / PI + spec) * lightsCol[i] * NdotL;
        }
        vec3 hemi = mix(vec3(0.08, 0.10, 0.14), vec3(0.25, 0.31, 0.44), 0.5 * N.z + 0.5);
        vec3 color = hemi * base + Lo;
        float fog = clamp((length(uCamPos - vWorldPos) - 2.8) / 4.4, 0.0, 0.65);
        color = mix(color, vec3(0.04, 0.06, 0.10), fog);
        color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
        color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
        fragColor = vec4(color, uAlpha);
      }`;

      function compileShader(type, src) {
        const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s;
      }
      let prog = null, vaoCube = null, vaoCyl = null, vaoSph = null;
      let cntCube = 0, cntCyl = 0, cntSph = 0, uLoc = {};

      function buildMeshVAO(pos, norm, idx) {
        const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
        const bp = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bp);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
        const bn = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bn);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(norm), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
        const bi = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bi);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
        return { vao, count: idx.length };
      }

      if (gl) {
        prog = gl.createProgram();
        gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, vsSource));
        gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, fsSource));
        gl.linkProgram(prog);
        uLoc = {
          vp: gl.getUniformLocation(prog, 'uViewProj'),
          m: gl.getUniformLocation(prog, 'uModel'),
          cam: gl.getUniformLocation(prog, 'uCamPos'),
          col: gl.getUniformLocation(prog, 'uBaseColor'),
          rough: gl.getUniformLocation(prog, 'uRoughness'),
          metal: gl.getUniformLocation(prog, 'uMetallic'),
          alpha: gl.getUniformLocation(prog, 'uAlpha'),
          floor: gl.getUniformLocation(prog, 'uIsFloor')
        };
        const cp = [], cn = [], ci = [];
        const faces = [
          [[0,0,1], [[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]]],
          [[0,0,-1], [[.5,-.5,-.5],[-.5,-.5,-.5],[-.5,.5,-.5],[.5,.5,-.5]]],
          [[1,0,0], [[.5,-.5,.5],[.5,-.5,-.5],[.5,.5,-.5],[.5,.5,.5]]],
          [[-1,0,0], [[-.5,-.5,-.5],[-.5,-.5,.5],[-.5,.5,.5],[-.5,.5,-.5]]],
          [[0,1,0], [[-.5,.5,.5],[.5,.5,.5],[.5,.5,-.5],[-.5,.5,-.5]]],
          [[0,-1,0], [[-.5,-.5,-.5],[.5,-.5,-.5],[.5,-.5,.5],[-.5,-.5,.5]]]
        ];
        faces.forEach(([n, verts], fi) => {
          verts.forEach(v => { cp.push(...v); cn.push(...n); });
          const b = fi * 4; ci.push(b, b+1, b+2, b, b+2, b+3);
        });
        const mCube = buildMeshVAO(cp, cn, ci); vaoCube = mCube.vao; cntCube = mCube.count;

        const yp = [], yn = [], yi = [], seg = 20;
        for (let i = 0; i <= seg; i++) {
          const a = (i / seg) * Math.PI * 2, cx = Math.cos(a), sy = Math.sin(a);
          yp.push(cx, sy, 0, cx, sy, 1); yn.push(cx, sy, 0, cx, sy, 0);
        }
        for (let i = 0; i < seg; i++) { const b = i * 2; yi.push(b, b+2, b+3, b, b+3, b+1); }
        const topC = yp.length / 3; yp.push(0, 0, 1); yn.push(0, 0, 1);
        for (let i = 0; i <= seg; i++) { const a = (i / seg) * Math.PI * 2; yp.push(Math.cos(a), Math.sin(a), 1); yn.push(0, 0, 1); }
        for (let i = 0; i < seg; i++) yi.push(topC, topC + 1 + i, topC + 2 + i);
        const mCyl = buildMeshVAO(yp, yn, yi); vaoCyl = mCyl.vao; cntCyl = mCyl.count;

        const sp = [], sn = [], si = [], lat = 12, lon = 18;
        for (let i = 0; i <= lat; i++) {
          const th = (i * Math.PI) / lat, st = Math.sin(th), ct = Math.cos(th);
          for (let j = 0; j <= lon; j++) {
            const ph = (j * 2 * Math.PI) / lon, x = st * Math.cos(ph), y = st * Math.sin(ph), z = ct;
            sp.push(x, y, z); sn.push(x, y, z);
          }
        }
        for (let i = 0; i < lat; i++) for (let j = 0; j < lon; j++) {
          const f = i * (lon + 1) + j, s = f + lon + 1; si.push(f, s, f + 1, s, s + 1, f + 1);
        }
        const mSph = buildMeshVAO(sp, sn, si); vaoSph = mSph.vao; cntSph = mSph.count;
      }

      function mat4Mul(a, b) {
        const o = new Float32Array(16);
        for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
          o[c*4+r] = a[0*4+r]*b[c*4+0] + a[1*4+r]*b[c*4+1] + a[2*4+r]*b[c*4+2] + a[3*4+r]*b[c*4+3];
        return o;
      }
      function mat4Persp(fov, asp, near, far) {
        const f = 1.0 / Math.tan(fov / 2), nf = 1 / (near - far);
        return new Float32Array([f/asp,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,(2*far*near)*nf,0]);
      }
      function mat4LookAt(eye, ctr, up) {
        let zx = eye[0]-ctr[0], zy = eye[1]-ctr[1], zz = eye[2]-ctr[2];
        let zl = Math.hypot(zx,zy,zz); zx/=zl; zy/=zl; zz/=zl;
        let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
        let xl = Math.hypot(xx,xy,xz); xx/=xl; xy/=xl; xz/=xl;
        let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
        return new Float32Array([xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0, -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(yx*eye[0]+yy*eye[1]+yz*eye[2]), -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1]);
      }
      function mat4TRS(tx, ty, tz, sx, sy, sz, yaw = 0) {
        const c = Math.cos(yaw), s = Math.sin(yaw);
        return new Float32Array([c*sx,s*sx,0,0, -s*sy,c*sy,0,0, 0,0,sz,0, tx,ty,tz,1]);
      }
      function mat4Segment(x0, y0, z0, x1, y1, z1, r) {
        let dx = x1-x0, dy = y1-y0, dz = z1-z0;
        const len = Math.max(1e-4, Math.hypot(dx,dy,dz));
        const zx = dx/len, zy = dy/len, zz = dz/len;
        let ux = 0, uy = 0, uz = 1; if (Math.abs(zz) > 0.95) { ux = 1; uz = 0; }
        let xx = uy*zz - uz*zy, xy = uz*zx - ux*zz, xz = ux*zy - uy*zx;
        const xl = Math.hypot(xx,xy,xz); xx/=xl; xy/=xl; xz/=xl;
        const yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
        return new Float32Array([xx*r,xy*r,xz*r,0, yx*r,yy*r,yz*r,0, zx*len,zy*len,zz*len,0, x0,y0,z0,1]);
      }

      function drawBox(tx, ty, tz, sx, sy, sz, col, rough = 0.4, metal = 0.1, yaw = 0, alpha = 1.0, isFloor = 0) {
        gl.bindVertexArray(vaoCube);
        gl.uniformMatrix4fv(uLoc.m, false, mat4TRS(tx, ty, tz, sx, sy, sz, yaw));
        gl.uniform3fv(uLoc.col, col); gl.uniform1f(uLoc.rough, rough); gl.uniform1f(uLoc.metal, metal);
        gl.uniform1f(uLoc.alpha, alpha); gl.uniform1i(uLoc.floor, isFloor);
        gl.drawElements(gl.TRIANGLES, cntCube, gl.UNSIGNED_SHORT, 0);
      }
      function drawCyl(x0, y0, z0, x1, y1, z1, r, col, rough = 0.35, metal = 0.3, alpha = 1.0) {
        gl.bindVertexArray(vaoCyl);
        gl.uniformMatrix4fv(uLoc.m, false, mat4Segment(x0, y0, z0, x1, y1, z1, r));
        gl.uniform3fv(uLoc.col, col); gl.uniform1f(uLoc.rough, rough); gl.uniform1f(uLoc.metal, metal);
        gl.uniform1f(uLoc.alpha, alpha); gl.uniform1i(uLoc.floor, 0);
        gl.drawElements(gl.TRIANGLES, cntCyl, gl.UNSIGNED_SHORT, 0);
      }
      function drawSph(tx, ty, tz, r, col, rough = 0.3, metal = 0.4, alpha = 1.0) {
        gl.bindVertexArray(vaoSph);
        gl.uniformMatrix4fv(uLoc.m, false, mat4TRS(tx, ty, tz, r, r, r, 0));
        gl.uniform3fv(uLoc.col, col); gl.uniform1f(uLoc.rough, rough); gl.uniform1f(uLoc.metal, metal);
        gl.uniform1f(uLoc.alpha, alpha); gl.uniform1i(uLoc.floor, 0);
        gl.drawElements(gl.TRIANGLES, cntSph, gl.UNSIGNED_SHORT, 0);
      }

      // Render one 6-DoF Universal Robots UR5e Manipulator + Parallel-Jaw Robotiq Gripper from exact IK!
      function drawUR5eArm(baseXY, ik, gripping) {
        drawCyl(baseXY[0], baseXY[1], 0.275, ik.shoulder[0], ik.shoulder[1], ik.shoulder[2], 0.028, [0.68, 0.74, 0.82], 0.25, 0.85);
        drawSph(ik.shoulder[0], ik.shoulder[1], ik.shoulder[2], 0.034, [0.14, 0.58, 0.88], 0.28, 0.68); // UR blue shoulder cap
        drawCyl(ik.shoulder[0], ik.shoulder[1], ik.shoulder[2], ik.elbow[0], ik.elbow[1], ik.elbow[2], 0.022, [0.78, 0.82, 0.88], 0.24, 0.85);
        drawSph(ik.elbow[0], ik.elbow[1], ik.elbow[2], 0.029, [0.14, 0.58, 0.88], 0.28, 0.68); // UR blue elbow cap
        drawCyl(ik.elbow[0], ik.elbow[1], ik.elbow[2], ik.wrist[0], ik.wrist[1], ik.wrist[2], 0.018, [0.78, 0.82, 0.88], 0.24, 0.85);
        drawSph(ik.wrist[0], ik.wrist[1], ik.wrist[2], 0.022, [0.14, 0.58, 0.88], 0.28, 0.68);
        // Vertical wrist-3 + parallel-jaw Robotiq 2F-85 gripper
        drawCyl(ik.tcp[0], ik.tcp[1], ik.tcp[2] + 0.018, ik.wrist[0], ik.wrist[1], ik.wrist[2], 0.012, [0.18, 0.22, 0.28], 0.3, 0.75);
        drawBox(ik.tcp[0], ik.tcp[1], ik.tcp[2] + 0.016, 0.028, gripping ? 0.098 : 0.122, 0.012, [0.16, 0.20, 0.26], 0.32, 0.7);
        const halfGap = gripping ? 0.046 : 0.058;
        const fingerCol = gripping ? [0.20, 0.92, 0.62] : [0.55, 0.62, 0.72];
        drawBox(ik.tcp[0], ik.tcp[1] - halfGap, ik.tcp[2] - 0.002, 0.018, 0.007, 0.028, fingerCol, 0.3, 0.5);
        drawBox(ik.tcp[0], ik.tcp[1] + halfGap, ik.tcp[2] - 0.002, 0.018, 0.007, 0.028, fingerCol, 0.3, 0.5);
      }

      function renderWebGLScene(snap, choreo, liveWells, tBlock) {
        if (!gl) return;
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const w = Math.floor(glCanvas.clientWidth * dpr), h = Math.floor(glCanvas.clientHeight * dpr);
        if (glCanvas.width !== w || glCanvas.height !== h) { glCanvas.width = w; glCanvas.height = h; }
        gl.viewport(0, 0, w, h);
        gl.clearColor(0.04, 0.06, 0.10, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.disable(gl.BLEND);

        // Smooth camera tracking
        camTarget[0] += (desiredCamTarget[0] - camTarget[0]) * 0.08;
        camTarget[1] += (desiredCamTarget[1] - camTarget[1]) * 0.08;
        camTarget[2] += (desiredCamTarget[2] - camTarget[2]) * 0.08;
        camDist += (desiredCamDist - camDist) * 0.08;

        const eye = [
          camTarget[0] - Math.cos(camPitch) * Math.cos(camYaw) * camDist,
          camTarget[1] - Math.cos(camPitch) * Math.sin(camYaw) * camDist,
          camTarget[2] + Math.sin(camPitch) * camDist
        ];
        const vp = mat4Mul(mat4Persp(0.70, w / Math.max(1, h), 0.05, 18.0), mat4LookAt(eye, camTarget, [0, 0, 1]));

        gl.useProgram(prog);
        gl.uniformMatrix4fv(uLoc.vp, false, vp);
        gl.uniform3fv(uLoc.cam, eye);

        const reag = REAGENTS[reagentId] || REAGENTS.aqueous_pbs;
        const pMat = PLATE_MATS[plateMatId] || PLATE_MATS.pp_standard;

        // 1. Floor & Wet Spill Zone (gloss scales with wet-floor friction mu!)
        const muVal = parseFloat(sldMu.value);
        drawBox(0.1, 0.0, -0.015, 4.4, 2.8, 0.03, [0.10, 0.13, 0.19], 0.65, 0.05, 0, 1.0, 1);
        drawCyl(0.16, 0.02, 0.001, 0.16, 0.02, 0.004, 0.25, [0.10, 0.45, 0.76], Math.max(0.05, muVal * 0.35), 0.18);

        // 2. STATION A (-0.82, 0): Opentrons Flex 12-Slot Workcell
        drawBox(-0.82, 0.0, 0.13, 0.56, 0.64, 0.26, [0.14, 0.18, 0.25], 0.45, 0.35);
        drawBox(-0.82, 0.0, 0.268, 0.52, 0.60, 0.016, [0.08, 0.10, 0.15], 0.35, 0.6);
        for (const px of [-1.06, -0.58]) for (const py of [-0.28, 0.28]) drawCyl(px, py, 0.27, px, py, 0.66, 0.013, [0.68, 0.73, 0.80], 0.25, 0.85);
        drawCyl(-1.06, -0.28, 0.66, -0.58, -0.28, 0.66, 0.012, [0.68, 0.73, 0.80], 0.25, 0.85);
        drawCyl(-1.06, 0.28, 0.66, -0.58, 0.28, 0.66, 0.012, [0.68, 0.73, 0.80], 0.25, 0.85);

        // Slot 1 Tiprack (-0.96, -0.17) with remaining tips!
        drawBox(POS_A_TIPRACK[0], POS_A_TIPRACK[1], 0.288, 0.10, 0.075, 0.024, [0.14, 0.38, 0.72], 0.35, 0.1);
        for (let tc = 0; tc < 6; tc++) {
          for (let tr = 0; tr < 4; tr++) {
            const tipIdx = tr * 6 + tc;
            if (tipIdx >= snap.idx) {
              const tx = POS_A_TIPRACK[0] - 0.035 + tc * 0.014, ty = POS_A_TIPRACK[1] - 0.022 + tr * 0.014;
              drawCyl(tx, ty, 0.300, tx, ty, 0.314, 0.0024, [0.85, 0.92, 0.98], 0.2, 0.05);
            }
          }
        }

        // Slot 12 Biohazard Tip Trash Bin (-0.96, +0.16)
        drawBox(POS_A_TRASH[0], POS_A_TRASH[1], 0.296, 0.09, 0.08, 0.038, [0.65, 0.16, 0.22], 0.42, 0.15);
        drawBox(POS_A_TRASH[0], POS_A_TRASH[1], 0.316, 0.074, 0.064, 0.004, [0.06, 0.07, 0.10], 0.7, 0.05);

        // Slot 2 4-Channel Reagent Reservoir (-0.825, +0.135) with live remaining fluid levels!
        drawBox(-0.825, 0.135, 0.286, 0.135, 0.085, 0.022, [0.20, 0.26, 0.34], 0.35, 0.1);
        const resNames = ['res:1', 'res:2', 'res:3', 'res:4'];
        const stockCols = [reag.rgb, [0.95, 0.58, 0.16], [0.22, 0.86, 0.55], [0.88, 0.30, 0.68]];
        resNames.forEach((rn, ri) => {
          const rv = snap.postRes[rn] !== undefined ? snap.postRes[rn] : 4000;
          if (rv > 1.0) {
            const hFrac = Math.max(0.15, Math.min(1.0, rv / 5000.0));
            drawBox(-0.870 + ri * 0.030, 0.135, 0.292 + 0.005 * hFrac, 0.022, 0.072, 0.010 * hFrac, stockCols[ri], 0.10, 0.05);
          }
        });

        // Slot 4 On-Deck Peltier Thermocycler / Heater-Shaker with Articulated Hinged Lid!
        const heatFrac = Math.max(0, Math.min(1, (tBlock - 25.0) / 70.0));
        const peltCol = [0.24 + 0.72 * heatFrac, 0.28 + 0.16 * (1 - heatFrac), 0.34 * (1 - heatFrac)];
        drawBox(POS_A_THERMO[0], POS_A_THERMO[1], 0.290, 0.14, 0.105, 0.026, peltCol, 0.28, 0.55);
        const lidRad = (choreo.aThermoLidDeg * Math.PI) / 180.0;
        const lidLen = 0.10;
        drawCyl(POS_A_THERMO[0], POS_A_THERMO[1] + 0.05, 0.305,
                POS_A_THERMO[0], POS_A_THERMO[1] + 0.05 - Math.cos(lidRad) * lidLen, 0.305 + Math.sin(lidRad) * lidLen,
                0.055, [0.30, 0.36, 0.45], 0.3, 0.7);

        // Slot 5 Magnetic Bead Module
        drawBox(POS_A_MAG[0], POS_A_MAG[1], 0.284, 0.13, 0.09, 0.016, [0.25, 0.28, 0.36], 0.35, 0.6);

        // 3. SINGLE CONTINUOUS PHYSICAL MICROPLATE + LIVE PER-WELL 3D LIQUID MENISCI!
        const pp = choreo.platePos;
        drawBox(pp[0], pp[1], pp[2], 0.128, 0.088, 0.015, pMat.col, pMat.rough, 0.05, choreo.plateYaw);
        const cyP = Math.cos(choreo.plateYaw), syP = Math.sin(choreo.plateYaw);
        const maxCap = activeProto.plate_format === 96 ? 360.0 : 112.0;
        Object.keys(liveWells).slice(0, 48).forEach(wn => {
          const v = liveWells[wn];
          if (v > 0.5) {
            const [lx, ly] = wellOffsetLocal(wn, activeProto.plate_format);
            const wx = pp[0] + cyP * lx - syP * ly;
            const wy = pp[1] + syP * lx + cyP * ly;
            const fillRatio = Math.min(1.2, v / (maxCap * 0.65));
            const isOver = simState.wellOverflow[wn];
            const wCol = isOver ? [0.98, 0.20, 0.28] : reag.rgb;
            const rWell = activeProto.plate_format === 384 ? 0.0028 : 0.0044;
            drawCyl(wx, wy, pp[2] + 0.003, wx, wy, pp[2] + 0.007 + 0.009 * fillRatio, rWell, wCol, 0.10, 0.05);
          }
        });
        // Pulsing 3D target reticle on active destination well!
        if (choreo.highlightWell) {
          const [lx, ly] = wellOffsetLocal(choreo.highlightWell, activeProto.plate_format);
          drawCyl(pp[0] + lx, pp[1] + ly, pp[2] + 0.015, pp[0] + lx, pp[1] + ly, pp[2] + 0.020, 0.0075, [0.98, 0.82, 0.18], 0.15, 0.1);
        }

        // 4. ANIMATED 3-AXIS OPENTRONS GANTRY, PLUNGER, ATTACHED TIP & LIQUID STREAM
        const gp = choreo.gantryPos;
        drawCyl(-1.06, gp[1], 0.62, -0.58, gp[1], 0.62, 0.012, [0.42, 0.49, 0.60], 0.25, 0.85); // X-bridge at exact Y!
        drawCyl(gp[0], -0.28, 0.64, gp[0], 0.28, 0.64, 0.009, [0.35, 0.42, 0.52], 0.25, 0.85); // Y-rail at exact X!
        drawCyl(gp[0], gp[1], gp[2] + 0.06, gp[0], gp[1], 0.63, 0.011, [0.55, 0.62, 0.72], 0.25, 0.85); // Z-leadscrew
        drawBox(gp[0], gp[1], gp[2] + 0.075, 0.052, 0.060, 0.105, [0.17, 0.21, 0.28], 0.30, 0.65); // Pipette body
        // Moving plunger rod
        const plZ = gp[2] + 0.13 + choreo.plungerFrac * 0.028;
        drawCyl(gp[0], gp[1], gp[2] + 0.12, gp[0], gp[1], plZ, 0.006, [0.92, 0.65, 0.18], 0.25, 0.8);
        // Nozzle barrel
        drawCyl(gp[0], gp[1], gp[2] - 0.025, gp[0], gp[1], gp[2] + 0.025, 0.0065, [0.78, 0.84, 0.92], 0.2, 0.85);
        if (choreo.tipAttached) {
          const tipCol = choreo.tipDirty ? [0.95, 0.32, 0.72] : (tipMatId === 'conductive_carbon_lls_tip' ? [0.22, 0.25, 0.30] : [0.78, 0.88, 0.96]);
          drawCyl(gp[0], gp[1], gp[2] - 0.068, gp[0], gp[1], gp[2] - 0.025, 0.0036, tipCol, 0.18, 0.1);
          if (choreo.tipFillFrac > 0.03) {
            drawCyl(gp[0], gp[1], gp[2] - 0.067, gp[0], gp[1], gp[2] - 0.067 + 0.038 * choreo.tipFillFrac, 0.0028, reag.rgb, 0.1, 0.05);
          }
          if (choreo.dispenseJet) {
            drawCyl(gp[0], gp[1], pp[2] + 0.008, gp[0], gp[1], gp[2] - 0.068, 0.0018, reag.rgb, 0.08, 0.0);
          }
        }
        // 3D source -> dest trajectory spline breadcrumbs!
        if (choreo.arcFrom && choreo.arcTo) {
          for (let k = 1; k <= 7; k++) {
            const pt = lerp3([choreo.arcFrom[0], choreo.arcFrom[1], 0.405], [choreo.arcTo[0], choreo.arcTo[1], 0.405], k / 8, 0.035);
            drawSph(pt[0], pt[1], pt[2], 0.0045, [0.22, 0.85, 0.98], 0.2, 0.1);
          }
        }

        // 5. CORRIDOR: SimReady Reagent Cart & Safety Hazard Cone
        drawBox(0.05, 0.25, 0.14, 0.24, 0.17, 0.018, [0.66, 0.72, 0.79], 0.24, 0.85);
        drawBox(0.05, 0.25, 0.29, 0.24, 0.17, 0.018, [0.66, 0.72, 0.79], 0.24, 0.85);
        for (const cx of [-0.05, 0.15]) for (const cy of [0.17, 0.33]) drawCyl(cx, cy, 0.0, cx, cy, 0.33, 0.008, [0.6, 0.66, 0.74], 0.25, 0.85);
        drawCyl(0.02, 0.25, 0.30, 0.02, 0.25, 0.37, 0.020, reag.rgb, 0.15, 0.1);
        drawBox(0.40, -0.25, 0.01, 0.12, 0.12, 0.02, [0.15, 0.16, 0.18], 0.6, 0.1);
        drawCyl(0.40, -0.25, 0.02, 0.40, -0.25, 0.21, 0.034, [0.95, 0.42, 0.08], 0.38, 0.05);

        // 6. ARTICULATED 14-DoF BIPEDAL MICRODUCK COURIER (Distance-Locked Non-Slip Gait!)
        const dp = choreo.duckPose;
        const cy = Math.cos(dp.yaw), sy = Math.sin(dp.yaw);
        const isWalking = dp.walkPhase > 0.001;
        const gaitL = isWalking ? Math.sin(dp.walkPhase) * 0.038 : 0.0;
        const gaitR = -gaitL;
        const liftL = isWalking ? Math.max(0, Math.cos(dp.walkPhase)) * 0.024 : 0.0;
        const liftR = isWalking ? Math.max(0, -Math.cos(dp.walkPhase)) * 0.024 : 0.0;
        const swayLat = isWalking ? Math.cos(dp.walkPhase) * 0.012 : 0.0;
        const bx = dp.x - sy * swayLat, by = dp.y + cy * swayLat;

        for (const [lat, sw, lf] of [[0.048, gaitL, liftL], [-0.048, gaitR, liftR]]) {
          const hx = bx - sy * lat, hy = by + cy * lat, hz = 0.165;
          const kx = hx + cy * (sw * 0.5 + 0.018), ky = hy + sy * (sw * 0.5 + 0.018), kz = 0.095 + lf * 0.55;
          const fx = dp.x - sy * lat + cy * sw, fy = dp.y + cy * lat + sy * sw, fz = 0.014 + lf;
          drawSph(hx, hy, hz, 0.018, [0.22, 0.26, 0.33], 0.35, 0.7);
          drawCyl(hx, hy, hz, kx, ky, kz, 0.013, [0.30, 0.36, 0.45], 0.35, 0.7);
          drawSph(kx, ky, kz, 0.015, [0.22, 0.80, 0.95], 0.3, 0.6);
          drawCyl(kx, ky, kz, fx, fy, fz, 0.011, [0.30, 0.36, 0.45], 0.35, 0.7);
          drawBox(fx + cy * 0.012, fy + sy * 0.012, fz, 0.072, 0.044, 0.016, [0.92, 0.58, 0.10], 0.4, 0.2, dp.yaw);
        }
        drawBox(bx, by, 0.212, 0.13, 0.105, 0.098, [0.95, 0.76, 0.14], 0.32, 0.18, dp.yaw);
        // Dorsal labware courier cradle
        drawBox(bx - cy * 0.015, by - sy * 0.015, 0.274, 0.135, 0.096, 0.022, [0.16, 0.21, 0.29], 0.35, 0.65, dp.yaw);
        const headX = bx + cy * 0.052, headY = by + sy * 0.052;
        drawSph(headX, headY, 0.295, 0.042, [0.96, 0.80, 0.18], 0.30, 0.15);
        drawBox(headX + cy * 0.042, headY + sy * 0.042, 0.290, 0.034, 0.036, 0.015, [0.95, 0.50, 0.08], 0.35, 0.1, dp.yaw);
        drawBox(headX + cy * 0.036, headY + sy * 0.036, 0.314, 0.018, 0.050, 0.015, [0.08, 0.10, 0.14], 0.2, 0.8, dp.yaw);

        // 7. STATION B (+1.00, 0): Dual 6-DoF UR5e, Incubator, Centrifuge, Washer & Sliding-Tray Plate Reader
        drawBox(1.00, 0.0, 0.13, 0.64, 0.74, 0.26, [0.14, 0.18, 0.25], 0.45, 0.35);
        drawBox(1.00, 0.0, 0.268, 0.60, 0.70, 0.016, [0.10, 0.13, 0.19], 0.32, 0.65);

        // Station-B Center Peltier Incubator (0.98, 0.00) with Heating Core & Hinged Door
        drawBox(1.03, 0.00, 0.345, 0.16, 0.16, 0.13, [0.20, 0.25, 0.33], 0.34, 0.5);
        drawBox(POS_B_INC[0], POS_B_INC[1], 0.292, 0.14, 0.11, 0.014, peltCol, 0.3, 0.6);

        // Station-B Refrigerated Centrifuge (1.12, -0.21) with Hinged Lid & Spinning Rotor!
        drawBox(1.12, -0.21, 0.32, 0.18, 0.17, 0.095, [0.76, 0.81, 0.88], 0.30, 0.45);
        drawCyl(1.12, -0.21, 0.35, 1.12, -0.21, 0.372, 0.062, [0.16, 0.20, 0.26], 0.3, 0.7);
        drawBox(1.12, -0.21, 0.375, 0.095, 0.026, 0.010, [0.35, 0.86, 0.98], 0.2, 0.8, choreo.bCentSpinRad);
        const cLidRad = (choreo.bCentLidDeg * Math.PI) / 180.0;
        drawCyl(1.19, -0.21, 0.375, 1.19 - Math.cos(cLidRad) * 0.14, -0.21, 0.375 + Math.sin(cLidRad) * 0.14, 0.064, [0.22, 0.50, 0.80], 0.25, 0.65);

        // Station-B 8-Channel Plate Washer (0.83, -0.17) with Vertical Reciprocating Manifold!
        drawBox(0.83, -0.17, 0.284, 0.135, 0.095, 0.012, [0.22, 0.27, 0.35], 0.35, 0.5);
        drawCyl(0.76, -0.17, 0.28, 0.76, -0.17, 0.39, 0.010, [0.6, 0.66, 0.74], 0.25, 0.8);
        drawBox(0.83, -0.17, 0.295 + choreo.bWasherHeadZ, 0.11, 0.075, 0.018, [0.58, 0.42, 0.92], 0.28, 0.6);

        // Station-B Multi-Mode Spectro Plate Reader (1.14, +0.21) with Motorized Sliding Drawer & Laser Beam!
        drawBox(1.15, 0.21, 0.35, 0.19, 0.17, 0.14, [0.16, 0.20, 0.27], 0.32, 0.55);
        const trayX = POS_B_READ_IN[0] + choreo.bReaderDrawerOut * (POS_B_READ_OUT[0] - POS_B_READ_IN[0]);
        drawBox(trayX, 0.21, 0.294, 0.145, 0.10, 0.010, [0.30, 0.36, 0.44], 0.3, 0.75);
        if (choreo.bReaderScanActive) {
          const wl = snap.step.wavelength_nm || activeProto.wavelength_nm;
          const bCol = wl < 380 ? [0.68, 0.35, 0.98] : (wl < 500 ? [0.20, 0.65, 0.99] : (wl < 570 ? [0.18, 0.96, 0.56] : [0.98, 0.64, 0.18]));
          const scanX = 1.09 + choreo.bReaderScanFrac * 0.10;
          drawCyl(scanX, 0.21, 0.305, scanX, 0.21, 0.41, 0.012, bCol, 0.1, 0.0);
        }

        // Render Left & Right 6-DoF UR5e Arms via Exact Closed-Form Inverse Kinematics!
        drawUR5eArm([0.89, -0.27], choreo.ikL, choreo.ur5eLGrip);
        drawUR5eArm([0.89, +0.27], choreo.ikR, choreo.ur5eRGrip);

        // Transparent Passes: Hinged Acrylic Incubator Door + Microduck Panoramic 13-Ray ToF Laser Fan
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        const dRad = (choreo.bIncDoorDeg * Math.PI) / 180.0;
        const doorX = 0.95 - Math.sin(dRad) * 0.07, doorY = 0.08 - (1 - Math.cos(dRad)) * 0.07;
        drawBox(doorX, doorY - 0.08 * Math.cos(dRad), 0.345, 0.012, 0.15, 0.12, [0.42, 0.80, 0.98], 0.10, 0.1, -dRad, 0.32);

        for (let r = -3; r <= 3; r++) {
          const ang = dp.yaw + r * 0.20;
          drawCyl(headX, headY, 0.31, headX + Math.cos(ang) * 0.32, headY + Math.sin(ang) * 0.32, 0.11, 0.0024, [0.15, 0.95, 0.62], 0.2, 0.0, 0.40);
        }
      }

      // =========================================================================
      // 7. REPLICATOR PIP, TIME-SYNCED 96/384 MICROPLATE MAP, GANTT & ODE CHARTS
      // =========================================================================
      // Clean 2D telemetry contexts (PiP removed for uncluttered viewport)
      const ganttCanvas = document.getElementById('ganttCanvas');
      const ganttCtx = ganttCanvas.getContext('2d');
      const plateCanvas = document.getElementById('plateCanvas');
      const plateCtx = plateCanvas.getContext('2d');
      const odeCanvas = document.getElementById('odeCanvas');
      const odeCtx = odeCanvas.getContext('2d');

      let currentLiveWells = {};
      let currentLiveConc = {};
      let currentLiveOpt = {};
      let currentLiveMix = {};

      ganttCanvas.addEventListener('click', (e) => {
        const rect = ganttCanvas.getBoundingClientRect();
        const padL = 104, padR = 10;
        const plotW = rect.width - padL - padR;
        const x = e.clientX - rect.left - padL;
        if (x >= 0 && plotW > 10) {
          const frac = Math.max(0, Math.min(0.999, x / plotW));
          if (stepSyncMode) {
            stepCursor = frac * simState.stepSnaps.length;
          } else {
            const tTarget = frac * simState.makespan;
            const idx = simState.stepSnaps.findIndex(s => tTarget >= s.tStart && tTarget <= s.tEnd);
            if (idx >= 0) {
              const sn = simState.stepSnaps[idx];
              stepCursor = idx + (tTarget - sn.tStart) / Math.max(0.01, sn.dur);
            }
          }
        }
      });

      plateCanvas.addEventListener('mousemove', (e) => {
        const rect = plateCanvas.getBoundingClientRect();
        const fmt = activeProto.plate_format;
        const rows = fmt === 384 ? 16 : 8, cols = fmt === 384 ? 24 : 12;
        const padL = 26, padT = 16, gw = rect.width - padL - 10, gh = rect.height - padT - 6;
        const c = Math.floor(((e.clientX - rect.left) - padL) / (gw / cols));
        const r = Math.floor(((e.clientY - rect.top) - padT) / (gh / rows));
        if (r >= 0 && r < rows && c >= 0 && c < cols) {
          const wn = String.fromCharCode(65 + r) + String(c + 1).padStart(2, '0');
          const v = currentLiveWells[wn];
          if (v !== undefined && v > 0.05) {
            const sig = currentLiveOpt[wn] || 0;
            const cn = currentLiveConc[wn] || 0;
            const mix = currentLiveMix[wn] || 0;
            document.getElementById('wellHoverInfo').innerHTML =
              `<span class="text-slate-200 truncate">Well <strong>${wn}</strong>: V=${v.toFixed(1)}µL · [C]=${cn.toFixed(2)} · η_mix=${mix.toFixed(2)} · Sig=${sig.toFixed(2)}</span><span class="text-sky-300 shrink-0">${activeProto.readout_unit}</span>`;
          } else {
            document.getElementById('wellHoverInfo').innerHTML =
              `<span class="truncate">Well <strong>${wn}</strong>: Empty (0.0 µL at current step)</span><span class="text-sky-300 shrink-0">${activeProto.readout_unit}</span>`;
          }
        }
      });

      function drawGantt(activeIdx, subFrac, tCurReal) {
        const w = ganttCanvas.width, h = ganttCanvas.height;
        ganttCtx.clearRect(0, 0, w, h);
        const lanes = [
          { lbl: 'OT-Flex Pip.', col: '#38bdf8' },
          { lbl: 'Peltier/Inc.', col: '#f59e0b' },
          { lbl: 'Wash / Spin', col: '#a78bfa' },
          { lbl: 'Duck / UR5e', col: '#34d399' },
          { lbl: 'Spectro Read', col: '#f472b6' }
        ];
        const padL = 86, padR = 10, padT = 6, laneH = (h - 12) / lanes.length;
        const plotW = w - padL - padR;

        lanes.forEach((ln, i) => {
          const y = padT + i * laneH;
          ganttCtx.fillStyle = '#64748b'; ganttCtx.font = '9.5px monospace';
          ganttCtx.fillText(ln.lbl, 4, y + laneH * 0.74);
          ganttCtx.strokeStyle = 'rgba(51,65,85,0.4)';
          ganttCtx.beginPath(); ganttCtx.moveTo(padL, y + laneH); ganttCtx.lineTo(w - padR, y + laneH); ganttCtx.stroke();
        });

        const laneOf = (inst) => {
          if (['liquid_handler', 'liquid_handler_p20', 'positive_displacement', 'chemputer'].includes(inst)) return 0;
          if (['thermocycler', 'incubator', 'heater_shaker'].includes(inst)) return 1;
          if (['washer', 'centrifuge', 'mag_deck'].includes(inst)) return 2;
          if (['microduck', 'ur5e_bimanual'].includes(inst)) return 3;
          return 4;
        };

        const N = Math.max(1, simState.stepSnaps.length);
        simState.stepSnaps.forEach((sn, i) => {
          const li = laneOf(sn.step.instrument);
          const x0 = stepSyncMode ? (padL + (i / N) * plotW) : (padL + (sn.tStart / simState.makespan) * plotW);
          const bw = stepSyncMode ? Math.max(3, (1 / N) * plotW - 1.5) : Math.max(3, (sn.dur / simState.makespan) * plotW);
          const y = padT + li * laneH + 2;
          ganttCtx.fillStyle = lanes[li].col;
          ganttCtx.globalAlpha = i === activeIdx ? 1.0 : (i < activeIdx ? 0.72 : 0.35);
          ganttCtx.fillRect(x0, y, bw, laneH - 4);
          // Also mark automatic Duck+UR5e transfer on lane 3 when crossing A<->B!
          if (sn.needsInterStationTransfer && li !== 3) {
            ganttCtx.fillStyle = '#34d399';
            ganttCtx.fillRect(x0, padT + 3 * laneH + 3, Math.max(2.5, bw * 0.42), laneH - 6);
          }
          ganttCtx.globalAlpha = 1.0;
        });

        const curFrac = stepSyncMode ? ((activeIdx + subFrac) / N) : (tCurReal / simState.makespan);
        const px = padL + curFrac * plotW;
        ganttCtx.strokeStyle = '#f8fafc'; ganttCtx.lineWidth = 1.5;
        ganttCtx.beginPath(); ganttCtx.moveTo(px, 2); ganttCtx.lineTo(px, h - 2); ganttCtx.stroke();
      }

      function viridisColor(t) {
        const x = Math.max(0, Math.min(1, t));
        const r = Math.round(255 * Math.min(1, Math.max(0, -0.15 + 1.45 * x)));
        const g = Math.round(255 * Math.sin(x * Math.PI * 0.88));
        const b = Math.round(255 * (0.45 + 0.50 * Math.sin(x * 2.4 + 0.5) * (1 - 0.55 * x)));
        return `rgb(${r},${g},${b})`;
      }

      function drawLiveMicroplate(snap, choreo) {
        const w = plateCanvas.width, h = plateCanvas.height;
        plateCtx.clearRect(0, 0, w, h);
        const fmt = activeProto.plate_format;
        const rows = fmt === 384 ? 16 : 8, cols = fmt === 384 ? 24 : 12;
        const padL = 26, padT = 16, gw = w - padL - 10, gh = h - padT - 6;
        const cw = gw / cols, ch = gh / rows;
        const maxCap = fmt === 96 ? 360.0 : 112.0;

        // Interpolate EXACT instantaneous per-well state at (snap, wellBlend)!
        const b = choreo.wellBlend;
        currentLiveWells = {}; currentLiveConc = {}; currentLiveOpt = {}; currentLiveMix = {};
        const allW = new Set([...Object.keys(snap.preVol), ...Object.keys(snap.postVol)]);
        allW.forEach(k => {
          currentLiveWells[k] = (snap.preVol[k] || 0) + ((snap.postVol[k] || 0) - (snap.preVol[k] || 0)) * b;
          currentLiveConc[k] = (snap.preConc[k] || 0) + ((snap.postConc[k] || 0) - (snap.preConc[k] || 0)) * b;
          currentLiveOpt[k] = (snap.preOpt[k] || 0) + ((snap.postOpt[k] || 0) - (snap.postOpt[k] || 0)) * b;
          currentLiveMix[k] = (snap.preMix[k] || 0) + ((snap.postMix[k] || 0) - (snap.preMix[k] || 0)) * b;
        });

        let mapObj = currentLiveWells, vMax = fmt === 96 ? 220.0 : 80.0;
        if (plateMode === 'optical') {
          mapObj = currentLiveOpt;
          const finVals = Object.values(simState.stepSnaps[simState.stepSnaps.length - 1].postOpt);
          vMax = finVals.length ? Math.max(...finVals, 1e-3) : 1.0;
        } else if (plateMode === 'conc') { mapObj = currentLiveConc; vMax = 1.0; }
        else if (plateMode === 'mix') { mapObj = currentLiveMix; vMax = 1.0; }

        plateCtx.fillStyle = '#64748b';
        plateCtx.font = fmt === 384 ? '8px monospace' : '9.5px monospace';
        for (let c = 0; c < cols; c += (fmt === 384 ? 2 : 1)) plateCtx.fillText(String(c + 1), padL + c * cw + 2, 11);
        for (let r = 0; r < rows; r += (fmt === 384 ? 2 : 1)) plateCtx.fillText(String.fromCharCode(65 + r), 8, padT + r * ch + ch * 0.74);

        const rad = Math.min(cw, ch) * 0.39;
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const wn = String.fromCharCode(65 + r) + String(c + 1).padStart(2, '0');
            const cx = padL + (c + 0.5) * cw, cy = padT + (r + 0.5) * ch;
            const liveV = currentLiveWells[wn] || 0;
            plateCtx.beginPath();
            plateCtx.arc(cx, cy, rad, 0, Math.PI * 2);
            if (liveV > 0.05) {
              const isOver = liveV > maxCap + 0.5;
              plateCtx.fillStyle = isOver ? '#f43f5e' : viridisColor((mapObj[wn] || 0) / Math.max(1e-5, vMax));
              plateCtx.fill();
              plateCtx.strokeStyle = wn === choreo.highlightWell ? '#facc15' : '#e2e8f0';
              plateCtx.lineWidth = wn === choreo.highlightWell ? 2.0 : 0.8;
              plateCtx.stroke();
            } else {
              plateCtx.fillStyle = '#e2e8f0';
              plateCtx.fill();
              plateCtx.strokeStyle = wn === choreo.highlightWell ? '#38bdf8' : '#1e293b';
              plateCtx.lineWidth = wn === choreo.highlightWell ? 1.8 : 0.7;
              plateCtx.stroke();
            }
          }
        }
      }

      function drawOdePlots(progressFrac) {
        const w = odeCanvas.width, h = odeCanvas.height;
        odeCtx.clearRect(0, 0, w, h);
        const N = simState.traceT.length;
        if (N < 2) return;
        const padL = 38, padR = 10, subH = (h - 10) / 3;
        const mapY = (v, y0, ph, mn, mx) => y0 + ph - Math.max(0, Math.min(1, (v - mn) / Math.max(1e-5, mx - mn))) * ph;

        function panel(idx, title, mn, mx, fn) {
          const y0 = 4 + idx * subH, ph = subH - 16, pw = w - padL - padR;
          odeCtx.fillStyle = '#475569'; odeCtx.font = '9.5px monospace'; odeCtx.fillText(title, padL, y0 + 8);
          odeCtx.strokeStyle = '#e2e8f0'; odeCtx.strokeRect(padL, y0 + 11, pw, ph);
          odeCtx.fillStyle = '#64748b'; odeCtx.font = '8.5px monospace';
          odeCtx.fillText(mx.toFixed(1), 2, y0 + 19); odeCtx.fillText(mn.toFixed(1), 2, y0 + 11 + ph);
          fn(padL, y0 + 11, pw, ph, mn, mx);
          const cx = padL + progressFrac * pw;
          odeCtx.strokeStyle = 'rgba(15,23,42,0.35)';
          odeCtx.beginPath(); odeCtx.moveTo(cx, y0 + 11); odeCtx.lineTo(cx, y0 + 11 + ph); odeCtx.stroke();
        }

        const tMaxP = Math.max(42, ...simState.traceTb) + 4, tMinP = Math.min(18, ...simState.traceTl) - 2;
        panel(0, '1 · Block T_b (amber) vs Sample T_l (cyan) [°C]', tMinP, tMaxP, (x0, y0, pw, ph, mn, mx) => {
          [['#f59e0b', simState.traceTb], ['#38bdf8', simState.traceTl]].forEach(([col, arr]) => {
            odeCtx.strokeStyle = col; odeCtx.lineWidth = 1.4; odeCtx.beginPath();
            arr.forEach((v, i) => { const x = x0 + (i / (N - 1)) * pw, y = mapY(v, y0, ph, mn, mx); if (i === 0) odeCtx.moveTo(x, y); else odeCtx.lineTo(x, y); });
            odeCtx.stroke();
          });
        });

        panel(1, '2 · Sim ODE (emerald) vs Real World Model (dashed blue) & 90% Conformal Band', 0.0, 1.05, (x0, y0, pw, ph, mn, mx) => {
          odeCtx.fillStyle = 'rgba(52,211,153,0.18)'; odeCtx.beginPath();
          simState.traceQ95.forEach((v, i) => { const x = x0 + (i / (N - 1)) * pw, y = mapY(v, y0, ph, mn, mx); if (i === 0) odeCtx.moveTo(x, y); else odeCtx.lineTo(x, y); });
          for (let i = N - 1; i >= 0; i--) odeCtx.lineTo(x0 + (i / (N - 1)) * pw, mapY(simState.traceQ05[i], y0, ph, mn, mx));
          odeCtx.closePath(); odeCtx.fill();
          odeCtx.strokeStyle = '#059669'; odeCtx.lineWidth = 1.8; odeCtx.beginPath();
          simState.traceX.forEach((v, i) => { const x = x0 + (i / (N - 1)) * pw, y = mapY(v, y0, ph, mn, mx); if (i === 0) odeCtx.moveTo(x, y); else odeCtx.lineTo(x, y); });
          odeCtx.stroke();
          if (simState.traceRealX) {
            odeCtx.strokeStyle = '#0284c7'; odeCtx.lineWidth = 1.8; odeCtx.setLineDash([4, 2]); odeCtx.beginPath();
            simState.traceRealX.forEach((v, i) => { const x = x0 + (i / (N - 1)) * pw, y = mapY(v, y0, ph, mn, mx); if (i === 0) odeCtx.moveTo(x, y); else odeCtx.lineTo(x, y); });
            odeCtx.stroke(); odeCtx.setLineDash([]);
          }
        });

        panel(2, '3 · Bessel (1,1) Slosh η/h_head vs Spill Limit 1.0', 0.0, 1.15, (x0, y0, pw, ph, mn, mx) => {
          const yL = mapY(1.0, y0, ph, mn, mx);
          odeCtx.strokeStyle = 'rgba(244,63,94,0.65)'; odeCtx.setLineDash([4, 3]);
          odeCtx.beginPath(); odeCtx.moveTo(x0, yL); odeCtx.lineTo(x0 + pw, yL); odeCtx.stroke(); odeCtx.setLineDash([]);
          odeCtx.strokeStyle = '#c084fc'; odeCtx.lineWidth = 1.5; odeCtx.beginPath();
          simState.traceSl.forEach((v, i) => { const x = x0 + (i / (N - 1)) * pw, y = mapY(v, y0, ph, mn, mx); if (i === 0) odeCtx.moveTo(x, y); else odeCtx.lineTo(x, y); });
          odeCtx.stroke();
        });
      }

      // =========================================================================
      // 8. MAIN 60 FPS STEP-SYNCHRONIZED REAL-TIME EXECUTION LOOP
      // =========================================================================
      let lastTS = performance.now();
      function tick(now) {
        const dt = Math.min(0.05, (now - lastTS) / 1000.0);
        lastTS = now;

        const N = Math.max(1, simState.stepSnaps.length);
        let activeIdx = Math.min(N - 1, Math.max(0, Math.floor(stepCursor)));
        let curSnap = simState.stepSnaps[activeIdx];

        if (playing && !estop) {
          if (stepSyncMode) {
            // Lifelike Step-Sync Duration: 2.3s per normal pipette op, 3.6s when Duck+UR5e transfer or thermal timelapse occurs!
            const visualDurS = (curSnap.needsInterStationTransfer || curSnap.dur > 60) ? 3.5 : 2.3;
            stepCursor += (dt * playSpeed) / visualDurS;
          } else {
            // 1:1 proportional makespan scan (18s full makespan at 1x)
            const dtReal = (dt * playSpeed) * (simState.makespan / 18.0);
            stepCursor += dtReal / Math.max(0.5, curSnap.dur);
          }
          if (stepCursor >= N) stepCursor = 0.0;
          activeIdx = Math.min(N - 1, Math.max(0, Math.floor(stepCursor)));
          curSnap = simState.stepSnaps[activeIdx];
          timeScrubber.value = Math.round((stepCursor / N) * 1000);
        }

        const subFrac = Math.max(0, Math.min(0.9999, stepCursor - activeIdx));
        const tCurReal = curSnap.tStart + subFrac * curSnap.dur;
        timeLabel.textContent = `Step ${activeIdx + 1}/${N} · ${formatDuration(tCurReal)}/${formatDuration(simState.makespan)}`;

        // Exact 3D multi-robot choreography + analytical 6-DoF IK!
        const choreo = computeChoreography(curSnap, subFrac);

        // Live trace sample index
        const traceIdx = Math.min(simState.traceT.length - 1, Math.max(0, activeIdx * 8 + Math.floor(subFrac * 8)));
        const tBlockNow = simState.traceTb[traceIdx] || 24.5;
        const tLiqNow = simState.traceTl[traceIdx] || 24.5;
        const sloshNow = simState.traceSl[traceIdx] || 0.04;

        // Update clean 1-line status bar & active protocol step row
        const st = curSnap.step;
        document.getElementById('vpStepNum').textContent = 'Step ' + (activeIdx + 1) + '/' + N;
        document.getElementById('vpStepDesc').textContent = estop
          ? 'E-STOP ACTIVE — ALL SERVOS TORQUE=0'
          : (st.op + ' · ' + st.source + ' → ' + st.dest + (st.volume_ul > 0 ? ' (' + st.volume_ul.toFixed(1) + ' µL)' : '') + ' · ' + choreo.subText);
        document.getElementById('hudTemp').textContent = tLiqNow.toFixed(1) + ' °C';

        highlightActiveStepDOM(activeIdx, subFrac, choreo.subText);

        if (estop) {
          document.getElementById('busFrameTxt').textContent = 'STS3215 ff ff fe 04 03 28 00 d2 [BROADCAST TORQUE=0]';
        } else {
          const tk = (2048 + Math.round(Math.sin(now * 0.008 + activeIdx) * 320)) & 0xfff;
          const lo = (tk & 0xff).toString(16).padStart(2, '0');
          const hi = ((tk >> 8) & 0xff).toString(16).padStart(2, '0');
          document.getElementById('busFrameTxt').textContent =
            'STS3215 ff ff fe 74 83 29 07 ' + lo + ' ' + hi + ' [120B CRC · 0.075ms]';
        }

        renderWebGLScene(curSnap, choreo, currentLiveWells, tBlockNow);
        if (activeTab === 'summary') drawLiveMicroplate(curSnap, choreo);
        if (activeTab === 'trajectories') drawOdePlots((activeIdx + subFrac) / N);
        if (activeTab === 'timeline') drawGantt(activeIdx, subFrac, tCurReal);

        requestAnimationFrame(tick);
      }

      // =========================================================================
      // 7. ROLLOUT HISTORY LEDGER (localStorage + Optional Local Server Sync)
      // =========================================================================
      const LEDGER_STORAGE_KEY = 'autolab_sim_rollout_ledger_v1';
      let rolloutHistory = [];
      let serverOnline = false;
      let logDebounceTimer = null;

      function loadHistoryFromStorage() {
        try {
          const raw = localStorage.getItem(LEDGER_STORAGE_KEY);
          if (raw) {
            const parsed = JSON.parse(raw);
            if (Array.isArray(parsed)) rolloutHistory = parsed;
          }
        } catch (_e) {
          rolloutHistory = [];
        }
      }

      function saveHistoryToStorage() {
        try {
          if (rolloutHistory.length > 100) rolloutHistory = rolloutHistory.slice(0, 100);
          localStorage.setItem(LEDGER_STORAGE_KEY, JSON.stringify(rolloutHistory));
        } catch (_e) {}
      }

      function buildCurrentProtocolSnapshot() {
        return {
          protocol_id: activeProto.protocol_id,
          title: activeProto.title,
          plate_format: activeProto.plate_format,
          kinetic_regime: activeProto.kinetic_regime,
          reagent_id: reagentId,
          labware_material: plateMatId,
          tip_material: tipMatId,
          ambient_rh: parseFloat(sldRh.value) / 100.0,
          wet_floor_mu: parseFloat(sldMu.value),
          domain_gap_scale: domainGapScale,
          initial_reservoirs_ul: activeProto.initial_reservoirs_ul || { 'res:1': 5000.0 },
          steps: workingSteps.map((s, i) => Object.assign({}, s, { step_index: i }))
        };
      }

      function computeClientStepDiff(prevProto, curProto) {
        if (!prevProto) return { summary: 'Initial baseline rollout', changes: [] };
        const changes = [];
        ['plate_format', 'reagent_id', 'labware_material', 'tip_material', 'ambient_rh', 'wet_floor_mu', 'domain_gap_scale'].forEach(k => {
          if (prevProto[k] !== curProto[k]) changes.push(k + ': ' + prevProto[k] + ' -> ' + curProto[k]);
        });
        const pSteps = prevProto.steps || [];
        const cSteps = curProto.steps || [];
        const nCommon = Math.min(pSteps.length, cSteps.length);
        const stepFields = ['op', 'instrument', 'source', 'dest', 'volume_ul', 'conc_scale', 'mix_cycles', 'target_temp_c', 'duration_s', 'rpm_or_rcf', 'wavelength_nm', 'pipette_model', 'new_tip', 'sealed', 'note'];
        for (let i = 0; i < nCommon; i++) {
          const ps = pSteps[i] || {}, cs = cSteps[i] || {};
          const flds = [];
          stepFields.forEach(fk => {
            if (ps[fk] !== cs[fk]) flds.push(fk + ' ' + ps[fk] + '->' + cs[fk]);
          });
          if (flds.length > 0) changes.push('step ' + i + ' (' + flds.join(', ') + ')');
        }
        if (cSteps.length > pSteps.length) changes.push('+' + (cSteps.length - pSteps.length) + ' step(s)');
        if (cSteps.length < pSteps.length) changes.push('-' + (pSteps.length - cSteps.length) + ' step(s)');
        return {
          summary: changes.length ? changes.slice(0, 4).join('; ') + (changes.length > 4 ? '; +' + (changes.length - 4) + ' more' : '') : 'No parameter changes',
          changes
        };
      }

      function computeMeanMixIndex() {
        if (!simState || !simState.stepSnaps || !simState.stepSnaps.length) return 0.0;
        const last = simState.stepSnaps[simState.stepSnaps.length - 1];
        const vals = Object.values(last.wells || {}).map(w => w.mix || 0);
        if (!vals.length) return 0.0;
        return vals.reduce((a, b) => a + b, 0) / vals.length;
      }

      async function checkLocalServerHealth() {
        if (window.location.protocol === 'file:') return;
        try {
          const resp = await fetch('/api/health', { method: 'GET' });
          if (resp.ok) {
            serverOnline = true;
            const pill = document.getElementById('ledgerSyncPill');
            if (pill) {
              pill.textContent = 'Server synced';
              pill.className = 'text-[10.5px] mono px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200';
            }
            const statusTxt = document.getElementById('historyStatusTxt');
            if (statusTxt) statusTxt.textContent = 'Rollouts saved to localStorage and synced to SQLite + JSONL server.';
            const btnCritic = document.getElementById('btnRunCritic');
            if (btnCritic) btnCritic.classList.remove('hidden');
          }
        } catch (_e) {
          serverOnline = false;
        }
      }

      function syncRecordToServer(rec) {
        if (!serverOnline) return;
        fetch('/api/rollouts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            run_id: rec.run_id,
            protocol_id: rec.protocol_id,
            protocol_name: rec.protocol_name,
            parent_run_id: rec.parent_run_id,
            source: 'studio_ui',
            protocol_json: rec.protocol_json,
            diff_from_parent: rec.diff_from_parent,
            sim_metrics: rec.sim_metrics,
            world_model_metrics: rec.world_model_metrics,
            critic_verdict: rec.critic_verdict
          })
        }).catch(() => {});
      }

      function recordRolloutToLedger(forceLog) {
        if (!simState || !activeProto) return;
        const protoSnap = buildCurrentProtocolSnapshot();
        const prevSame = rolloutHistory.find(r => r.protocol_id === activeProto.protocol_id) || null;
        const diffObj = computeClientStepDiff(prevSame ? prevSame.protocol_json : null, protoSnap);
        if (!forceLog && prevSame && diffObj.changes.length === 0) return;

        const runId = 'run_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 6);
        const violCount = (simState.violations || []).length;
        const rec = {
          run_id: runId,
          timestamp: new Date().toISOString(),
          protocol_id: activeProto.protocol_id,
          protocol_name: activeProto.title,
          parent_run_id: prevSame ? prevSame.run_id : null,
          source: 'studio_ui',
          protocol_json: protoSnap,
          diff_from_parent: diffObj,
          sim_metrics: {
            assay_z_prime: Number(simState.zPrime.toFixed(4)),
            total_evap_loss_pct: Number(simState.evapPct.toFixed(3)),
            replicate_cv_pct: Number(simState.cvPct.toFixed(3)),
            mean_mixing_index: Number(computeMeanMixIndex().toFixed(4)),
            makespan_s: Number(simState.makespan.toFixed(2)),
            violation_count: violCount
          },
          world_model_metrics: {
            sim_vs_real_conversion_gap: Number(simState.wmMeanGap.toFixed(5)),
            mean_conformal_radius: Number(simState.wmMeanUnc.toFixed(5)),
            max_latent_drift: Number(simState.maxDrift.toFixed(5))
          },
          critic_verdict: {
            verdict: violCount === 0 ? 'GO' : 'BLOCKED',
            violations: (simState.violations || []).slice(0, 8)
          },
          real_outcome: null
        };
        rolloutHistory.unshift(rec);
        saveHistoryToStorage();
        syncRecordToServer(rec);
        updateHistoryBadge();
        if (activeTab === 'history') renderHistoryPanel();
      }

      function scheduleRolloutLog() {
        if (logDebounceTimer) clearTimeout(logDebounceTimer);
        logDebounceTimer = setTimeout(() => recordRolloutToLedger(false), 450);
      }

      function updateHistoryBadge() {
        const badge = document.getElementById('historyCountBadge');
        if (badge) badge.textContent = String(rolloutHistory.length);
      }

      function renderRunComparison() {
        const selA = document.getElementById('cmpRunA');
        const selB = document.getElementById('cmpRunB');
        const box = document.getElementById('cmpDiffBox');
        if (!selA || !selB || !box) return;
        const rA = rolloutHistory.find(r => r.run_id === selA.value);
        const rB = rolloutHistory.find(r => r.run_id === selB.value);
        if (!rA || !rB) {
          box.textContent = 'Run at least 2 rollouts to compare KPI deltas and parameter diffs.';
          return;
        }
        const dZ = (rB.sim_metrics.assay_z_prime - rA.sim_metrics.assay_z_prime);
        const dEv = (rB.sim_metrics.total_evap_loss_pct - rA.sim_metrics.total_evap_loss_pct);
        const dCv = (rB.sim_metrics.replicate_cv_pct - rA.sim_metrics.replicate_cv_pct);
        const dV = (rB.sim_metrics.violation_count - rA.sim_metrics.violation_count);
        const diff = computeClientStepDiff(rA.protocol_json, rB.protocol_json);
        box.innerHTML =
          '<div class="flex flex-wrap gap-x-4 gap-y-1 text-slate-700">' +
          '<span>&Delta;Z&prime;: <strong>' + (dZ >= 0 ? '+' : '') + dZ.toFixed(3) + '</strong></span>' +
          '<span>&Delta;Evap: <strong>' + (dEv >= 0 ? '+' : '') + dEv.toFixed(2) + '%</strong></span>' +
          '<span>&Delta;CV: <strong>' + (dCv >= 0 ? '+' : '') + dCv.toFixed(2) + '%</strong></span>' +
          '<span>&Delta;Violations: <strong>' + (dV >= 0 ? '+' : '') + dV + '</strong></span>' +
          '</div>' +
          '<div class="mt-1 text-slate-500">Diff (A &rarr; B): ' + diff.summary + '</div>';
      }

      function renderHistoryPanel() {
        updateHistoryBadge();
        const selA = document.getElementById('cmpRunA');
        const selB = document.getElementById('cmpRunB');
        const listEl = document.getElementById('historyList');
        if (!listEl) return;

        if (selA && selB) {
          const prevA = selA.value, prevB = selB.value;
          const opts = rolloutHistory.map((r, i) =>
            '<option value="' + r.run_id + '">#' + (rolloutHistory.length - i) + ' ' + r.protocol_name.slice(0, 22) + ' (Z&prime;=' + r.sim_metrics.assay_z_prime.toFixed(2) + ')</option>'
          ).join('');
          selA.innerHTML = opts;
          selB.innerHTML = opts;
          if (rolloutHistory.length >= 2) {
            selA.value = rolloutHistory.some(r => r.run_id === prevA) ? prevA : rolloutHistory[1].run_id;
            selB.value = rolloutHistory.some(r => r.run_id === prevB) ? prevB : rolloutHistory[0].run_id;
          }
          renderRunComparison();
        }

        if (!rolloutHistory.length) {
          listEl.innerHTML = '<div class="text-slate-400 text-[11px] py-3 text-center">No rollouts logged yet. Edit any parameter or click Run Rollout.</div>';
          return;
        }

        listEl.innerHTML = rolloutHistory.map((r, idx) => {
          const safe = (r.sim_metrics.violation_count || 0) === 0;
          const safetyPill = safe
            ? '<span class="px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 mono text-[10px]">GO</span>'
            : '<span class="px-1.5 py-0.5 rounded bg-rose-50 text-rose-700 mono text-[10px]">' + r.sim_metrics.violation_count + ' err</span>';
          const realPill = r.real_outcome
            ? '<span class="px-1.5 py-0.5 rounded bg-sky-50 text-sky-700 mono text-[10px]">Real Z&prime;=' + (r.real_outcome.measured_z_prime ?? 'n/a') + '</span>'
            : '';
          const tsShort = (r.timestamp || '').replace('T', ' ').slice(5, 19);
          return (
            '<div class="p-2.5 rounded-lg border border-slate-200 bg-white space-y-1.5" data-run-card="' + r.run_id + '">' +
              '<div class="flex flex-wrap items-center justify-between gap-1.5">' +
                '<div class="flex items-center gap-1.5 min-w-0">' +
                  '<span class="mono text-[10.5px] text-slate-400">#' + (rolloutHistory.length - idx) + '</span>' +
                  '<span class="font-medium text-slate-800 truncate">' + r.protocol_name + '</span>' +
                  safetyPill + realPill +
                '</div>' +
                '<div class="flex items-center gap-1">' +
                  '<span class="mono text-[10px] text-slate-400">' + tsShort + '</span>' +
                  '<button data-load-run="' + r.run_id + '" class="pill-btn !py-0.5 !px-2 !text-[10.5px]">Load</button>' +
                  '<button data-outcome-run="' + r.run_id + '" class="pill-btn !py-0.5 !px-2 !text-[10.5px]">Log Real</button>' +
                '</div>' +
              '</div>' +
              '<div class="flex flex-wrap gap-x-3 gap-y-0.5 mono text-[10.5px] text-slate-600">' +
                '<span>Z&prime;=' + r.sim_metrics.assay_z_prime.toFixed(3) + '</span>' +
                '<span>Evap=' + r.sim_metrics.total_evap_loss_pct.toFixed(2) + '%</span>' +
                '<span>Mix=' + (r.sim_metrics.mean_mixing_index || 0).toFixed(2) + '</span>' +
                '<span>Unc=&plusmn;' + (r.world_model_metrics.mean_conformal_radius || 0).toFixed(3) + '</span>' +
              '</div>' +
              '<div class="text-[10.5px] text-slate-500 truncate">' + (r.diff_from_parent ? r.diff_from_parent.summary : '') + '</div>' +
              '<div class="hidden pt-2 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-5 gap-1.5 items-end" data-outcome-form="' + r.run_id + '">' +
                '<label class="text-[10px] text-slate-500">Real Z&prime;<input type="number" step="0.01" data-f-z class="field-input !py-0.5 text-[11px] mono mt-0.5" placeholder="0.88" value="' + (r.real_outcome && r.real_outcome.measured_z_prime != null ? r.real_outcome.measured_z_prime : '') + '"></label>' +
                '<label class="text-[10px] text-slate-500">Evap %<input type="number" step="0.1" data-f-ev class="field-input !py-0.5 text-[11px] mono mt-0.5" placeholder="2.1" value="' + (r.real_outcome && r.real_outcome.measured_evap_pct != null ? r.real_outcome.measured_evap_pct : '') + '"></label>' +
                '<label class="text-[10px] text-slate-500">Wet-lab<select data-f-pass class="field-input !py-0.5 text-[11px] mt-0.5"><option value="true">Passed</option><option value="false">Failed</option></select></label>' +
                '<label class="text-[10px] text-slate-500">Notes<input type="text" data-f-note class="field-input !py-0.5 text-[11px] mt-0.5" placeholder="assay note" value="' + (r.real_outcome && r.real_outcome.notes ? String(r.real_outcome.notes).replace(/"/g, '&quot;') : '') + '"></label>' +
                '<button data-save-outcome="' + r.run_id + '" class="px-2.5 py-1 rounded-md bg-sky-600 text-white text-[11px] font-medium cursor-pointer">Save</button>' +
              '</div>' +
            '</div>'
          );
        }).join('');

        listEl.querySelectorAll('[data-load-run]').forEach(btn => {
          btn.addEventListener('click', () => {
            const rec = rolloutHistory.find(r => r.run_id === btn.dataset.loadRun);
            if (!rec) return;
            const snap = rec.protocol_json;
            const base = protocols.find(p => p.protocol_id === rec.protocol_id);
            if (base && activeProto.protocol_id !== base.protocol_id) {
              activeProto = base;
              elProtoSel.value = base.protocol_id;
            }
            if (snap.reagent_id && REAGENTS[snap.reagent_id]) { reagentId = snap.reagent_id; selReagent.value = reagentId; }
            if (snap.labware_material && PLATE_MATS[snap.labware_material]) { plateMatId = snap.labware_material; selPlateMat.value = plateMatId; }
            if (snap.tip_material && TIP_MATS[snap.tip_material]) { tipMatId = snap.tip_material; selTipMat.value = tipMatId; }
            workingSteps = (snap.steps || []).map((s, i) => Object.assign({}, s, { step_index: i }));
            selectedEditIdx = 0;
            stepCursor = 0.0;
            simulateLiveProtocol();
            syncEditorFromStep(0);
            syncRawJsonFromState();
          });
        });

        listEl.querySelectorAll('[data-outcome-run]').forEach(btn => {
          btn.addEventListener('click', () => {
            const form = listEl.querySelector('[data-outcome-form="' + btn.dataset.outcomeRun + '"]');
            if (form) form.classList.toggle('hidden');
          });
        });

        listEl.querySelectorAll('[data-save-outcome]').forEach(btn => {
          btn.addEventListener('click', async () => {
            const rid = btn.dataset.saveOutcome;
            const form = listEl.querySelector('[data-outcome-form="' + rid + '"]');
            const rec = rolloutHistory.find(r => r.run_id === rid);
            if (!form || !rec) return;
            const zVal = form.querySelector('[data-f-z]').value;
            const evVal = form.querySelector('[data-f-ev]').value;
            const passVal = form.querySelector('[data-f-pass]').value === 'true';
            const noteVal = form.querySelector('[data-f-note]').value;
            const outcome = {
              measured_z_prime: zVal !== '' ? parseFloat(zVal) : null,
              measured_evap_pct: evVal !== '' ? parseFloat(evVal) : null,
              passed_wetlab: passVal,
              notes: noteVal,
              recorded_at: new Date().toISOString()
            };
            rec.real_outcome = outcome;
            saveHistoryToStorage();
            if (serverOnline) {
              try {
                await fetch('/api/rollouts/' + encodeURIComponent(rid) + '/real-outcome', {
                  method: 'PATCH',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ real_outcome: outcome })
                });
              } catch (_e) {}
            }
            renderHistoryPanel();
          });
        });
      }

      function downloadTextFile(filename, content, mimeType) {
        const blob = new Blob([content], { type: mimeType || 'application/x-ndjson;charset=utf-8' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = filename;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1500);
      }

      function buildPosttrainPairsJsonl() {
        const byId = {};
        rolloutHistory.forEach(r => { byId[r.run_id] = r; });
        const lines = [];
        rolloutHistory.forEach(rec => {
          if (rec.parent_run_id && byId[rec.parent_run_id]) {
            const par = byId[rec.parent_run_id];
            const score = r => -3 * (r.sim_metrics.violation_count || 0) + 1.5 * (r.sim_metrics.assay_z_prime || 0) - 0.05 * (r.sim_metrics.total_evap_loss_pct || 0);
            const sP = score(par), sC = score(rec);
            if (Math.abs(sC - sP) >= 1e-3) {
              const chosen = sC > sP ? rec : par;
              const rejected = sC > sP ? par : rec;
              lines.push(JSON.stringify({
                record_type: 'preference_pair',
                protocol_id: rec.protocol_id,
                protocol_name: rec.protocol_name,
                prompt: 'Optimize or repair lab protocol ' + rec.protocol_name + ' to satisfy physical safety invariants and maximize assay Z-prime.',
                chosen_protocol: chosen.protocol_json,
                rejected_protocol: rejected.protocol_json,
                diff: computeClientStepDiff(rejected.protocol_json, chosen.protocol_json),
                sim_metrics_delta: {
                  delta_assay_z_prime: Number((chosen.sim_metrics.assay_z_prime - rejected.sim_metrics.assay_z_prime).toFixed(4)),
                  delta_total_evap_loss_pct: Number((chosen.sim_metrics.total_evap_loss_pct - rejected.sim_metrics.total_evap_loss_pct).toFixed(3))
                },
                critic_verdict: chosen.critic_verdict
              }));
            }
          }
        });
        return lines.join('\n') + (lines.length ? '\n' : '');
      }

      document.getElementById('cmpRunA').addEventListener('change', renderRunComparison);
      document.getElementById('cmpRunB').addEventListener('change', renderRunComparison);
      document.getElementById('btnExportJsonl').addEventListener('click', () => {
        const txt = rolloutHistory.map(r => JSON.stringify(r)).join('\n') + (rolloutHistory.length ? '\n' : '');
        downloadTextFile('rollouts.jsonl', txt, 'application/x-ndjson;charset=utf-8');
      });
      document.getElementById('btnExportPosttrain').addEventListener('click', () => {
        downloadTextFile('posttrain_pairs.jsonl', buildPosttrainPairsJsonl(), 'application/x-ndjson;charset=utf-8');
      });
      document.getElementById('btnClearHistory').addEventListener('click', () => {
        rolloutHistory = [];
        saveHistoryToStorage();
        renderHistoryPanel();
      });
      document.getElementById('btnRunCritic').addEventListener('click', async () => {
        const banner = document.getElementById('criticBanner');
        const decLbl = document.getElementById('criticDecisionLbl');
        const formLbl = document.getElementById('criticFormalLbl');
        const fbTxt = document.getElementById('criticFeedbackTxt');
        if (!serverOnline) return;
        try {
          const resp = await fetch('/api/critic/evaluate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ protocol: buildCurrentProtocolSnapshot(), run_loop: false, log_to_ledger: true })
          });
          const data = await resp.json();
          const rep = data.report || {};
          banner.classList.remove('hidden');
          decLbl.textContent = rep.gate_decision || 'unknown';
          decLbl.className = 'mono ' + (rep.gate_decision === 'approve_for_wetlab' ? 'text-emerald-700' : (rep.gate_decision === 'human_review_required' ? 'text-amber-700' : 'text-rose-700'));
          formLbl.textContent = rep.formal_verification ? rep.formal_verification.formal_backend : '';
          fbTxt.textContent = rep.feedback_for_brain || '';
        } catch (err) {
          banner.classList.remove('hidden');
          decLbl.textContent = 'error';
          fbTxt.textContent = String(err);
        }
      });

      // Hook Run Rollout button & protocol edits to automatically persist history
      document.getElementById('btnRunRollout').addEventListener('click', () => {
        recordRolloutToLedger(true);
      });
      [selStepOp, selStepInst, inpStepSource, inpStepDest, inpStepVol, inpStepConc, inpStepTemp, inpStepDur, inpStepMix, inpStepRpm, inpStepWl, selStepPipette, chkStepNewTip, chkStepSealed, inpStepNote, selReagent, selPlateMat, selTipMat, selPlateFmt].forEach(el => {
        el.addEventListener('change', scheduleRolloutLog);
      });

      // =========================================================================
      // 10. PROTOCOL MOLECULE 2D + INTERACTIVE 3D STRUCTURE VIEWER
      // =========================================================================
      const MOL_REG = LEDGER.molecule_registry || { molecules: {}, reservoir_map: {}, liquid_class_map: {}, generic_protocol_map: {} };
      const CPK_STYLE = {
        H:  { fill: '#e2e8f0', hi: '#ffffff', rim: '#94a3b8', r: 0.30 },
        C:  { fill: '#334155', hi: '#94a3b8', rim: '#0f172a', r: 0.44 },
        N:  { fill: '#2563eb', hi: '#93c5fd', rim: '#1e3a8a', r: 0.43 },
        O:  { fill: '#dc2626', hi: '#fca5a5', rim: '#7f1d1d', r: 0.41 },
        P:  { fill: '#ea580c', hi: '#fdba74', rim: '#9a3412', r: 0.50 },
        S:  { fill: '#eab308', hi: '#fef08a', rim: '#854d0e', r: 0.50 },
        F:  { fill: '#10b981', hi: '#a7f3d0', rim: '#065f46', r: 0.39 },
        Cl: { fill: '#16a34a', hi: '#86efac', rim: '#14532d', r: 0.48 },
        Br: { fill: '#991b1b', hi: '#f87171', rim: '#450a0a', r: 0.52 },
        I:  { fill: '#7e22ce', hi: '#d8b4fe', rim: '#4c1d95', r: 0.54 },
        B:  { fill: '#ec4899', hi: '#fbcfe8', rim: '#9d174d', r: 0.46 },
        K:  { fill: '#8b5cf6', hi: '#ddd6fe', rim: '#4c1d95', r: 0.56 },
        Na: { fill: '#7c3aed', hi: '#c4b5fd', rim: '#4c1d95', r: 0.54 },
        Fe: { fill: '#c2410c', hi: '#fed7aa', rim: '#7c2d12', r: 0.56 },
        Au: { fill: '#d97706', hi: '#fde68a', rim: '#78350f', r: 0.58 },
        Pd: { fill: '#0d9488', hi: '#99f6e4', rim: '#134e4a', r: 0.58 }
      };
      const DEFAULT_CPK = { fill: '#64748b', hi: '#cbd5e1', rim: '#1e293b', r: 0.44 };

      let molAutoSpin = true;
      let activeMolViewers = [];
      let activeModalViewer = null;
      let modalShowLabels = true;
      let modalSpin = true;
      let lastMolAnimMs = performance.now();

      function fuzzyMatchCustomSource(srcText) {
        const s = String(srcText || '').toLowerCase();
        if (!s || s === 'plate' || s === 'plate1' || s === 'pipette' || s === 'tiprack') return [];
        const kw = [
          ['tmb', 'tmb', 'TMB Substrate'],
          ['bca', 'bca', 'BCA Reagent'],
          ['bradford', 'coomassie_g250', 'Bradford Dye'],
          ['coomassie', 'coomassie_g250', 'Coomassie Dye'],
          ['mtt', 'mtt', 'MTT Reagent'],
          ['dmso', 'dmso', 'DMSO Solvent'],
          ['ethanol', 'ethanol', 'Ethanol Wash'],
          ['etoh', 'ethanol', 'Ethanol Wash'],
          ['glycerol', 'glycerol', 'Glycerol Matrix'],
          ['sybr', 'sybr_green_i', 'SYBR Green I'],
          ['picogreen', 'picogreen', 'PicoGreen Dye'],
          ['fluorescein', 'fluorescein', 'Fluorescein'],
          ['dapi', 'dapi', 'DAPI Stain'],
          ['luminol', 'luminol', 'Luminol ECL'],
          ['luciferin', 'luciferin', 'D-Luciferin'],
          ['cas9', 'cas9_rnp', 'Cas9 RNP'],
          ['bsa', 'bsa', 'BSA Protein'],
          ['igg', 'igg_antibody', 'IgG Antibody'],
          ['antibody', 'igg_antibody', 'Antibody'],
          ['hrp', 'hrp_enzyme', 'HRP Conjugate'],
          ['taq', 'taq_polymerase', 'Taq Polymerase'],
          ['dna', 'dsdna', 'dsDNA'],
          ['plasmid', 'plasmid_dna', 'Plasmid DNA'],
          ['rna', 'mrna', 'RNA Template'],
          ['tris', 'tris', 'Tris Buffer'],
          ['pbs', 'pbs_h2po4', 'PBS Buffer'],
          ['citrate', 'citrate', 'Citrate Buffer'],
          ['imid', 'imidazole', 'Imidazole'],
          ['edta', 'edta', 'EDTA'],
          ['h2so4', 'h2so4', 'H2SO4 Stop'],
          ['hcl', 'hcl', 'HCl Acid'],
          ['aucl', 'haucl4', 'HAuCl4 Precursor'],
          ['ascorb', 'ascorbic_acid', 'L-Ascorbic Acid'],
          ['pd', 'pd_dppf_cl2', 'Pd Catalyst'],
          ['boron', 'phenylboronic_acid', 'Boronic Acid'],
          ['dioxane', 'dioxane', '1,4-Dioxane'],
          ['water', 'water', 'Water'],
          ['spri', 'spri_bead', 'SPRI Beads']
        ];
        const hits = [];
        for (const [needle, id, role] of kw) {
          if (s.includes(needle) && MOL_REG.molecules[id]) hits.push({ id, role });
        }
        return hits;
      }

      function resolveActiveProtocolMolecules() {
        const seen = new Set();
        const out = [];
        const resMap = MOL_REG.reservoir_map || {};
        const genMap = MOL_REG.generic_protocol_map || {};
        const liqMap = MOL_REG.liquid_class_map || {};

        function pushMol(id, role, source) {
          if (!MOL_REG.molecules || !MOL_REG.molecules[id] || seen.has(id)) return;
          seen.add(id);
          out.push({ id, role, source, mol: MOL_REG.molecules[id] });
        }

        for (const st of workingSteps) {
          const src = String(st.source || '').trim();
          if (!src) continue;
          if (resMap[src]) {
            for (const item of resMap[src]) pushMol(item.id, item.role, src);
          } else if (src.startsWith('reservoir:') && !genMap[activeProto.protocol_id]) {
            for (const item of fuzzyMatchCustomSource(src)) pushMol(item.id, item.role, src);
          } else if (!src.match(/^[A-P]\d{1,2}$/i) && !src.startsWith('plate') && !src.startsWith('res:')) {
            for (const item of fuzzyMatchCustomSource(src)) pushMol(item.id, item.role, src);
          }
        }

        if (genMap[activeProto.protocol_id]) {
          for (const item of genMap[activeProto.protocol_id]) {
            pushMol(item.id, item.role, 'protocol_stock');
          }
        }

        // If user switched liquid class or nothing resolved yet, include active liquid class species
        if ((reagentId && reagentId !== activeProto.default_reagent_id) || out.length === 0) {
          if (liqMap[reagentId]) {
            for (const item of liqMap[reagentId]) {
              pushMol(item.id, item.role, 'liquid_class:' + reagentId);
            }
          }
        }
        return out;
      }

      function computeBoundsRadius(struct3d) {
        let maxR = 1.6;
        for (const a of (struct3d.atoms || [])) {
          const d = Math.hypot(a[1], a[2], a[3]);
          if (d > maxR) maxR = d;
        }
        return maxR;
      }

      function drawMolecule3D(viewer) {
        const canvas = viewer.canvas;
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const rect = canvas.getBoundingClientRect();
        const cssW = Math.max(120, Math.round(rect.width || canvas.clientWidth || 180));
        const cssH = Math.max(110, Math.round(rect.height || canvas.clientHeight || 150));
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
          canvas.width = Math.round(cssW * dpr);
          canvas.height = Math.round(cssH * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        // Clean subtle light background
        const bgGrad = ctx.createLinearGradient(0, 0, 0, cssH);
        bgGrad.addColorStop(0, '#f8fafc');
        bgGrad.addColorStop(1, '#f1f5f9');
        ctx.fillStyle = bgGrad;
        ctx.fillRect(0, 0, cssW, cssH);

        const atoms = viewer.struct3d.atoms || [];
        const bonds = viewer.struct3d.bonds || [];
        if (!atoms.length) return;

        const cy = Math.cos(viewer.rotY), sy = Math.sin(viewer.rotY);
        const cx = Math.cos(viewer.rotX), sx = Math.sin(viewer.rotX);
        const camDist = viewer.boundR * 3.4 + 4.5;
        const scale = (Math.min(cssW, cssH) * 0.42 * viewer.zoom) / (viewer.boundR + 0.85);
        const ox = cssW * 0.5;
        const oy = cssH * 0.5;

        const proj = new Array(atoms.length);
        for (let i = 0; i < atoms.length; i++) {
          const a = atoms[i];
          const x1 = a[1] * cy + a[3] * sy;
          const z1 = -a[1] * sy + a[3] * cy;
          const y2 = a[2] * cx - z1 * sx;
          const z2 = a[2] * sx + z1 * cx;
          const persp = camDist / Math.max(1.2, camDist - z2);
          const style = CPK_STYLE[a[0]] || DEFAULT_CPK;
          const radius = Math.max(2.6, Math.min(22, style.r * scale * persp * 0.78));
          const fog = Math.max(0, Math.min(0.45, (viewer.boundR - z2) / (viewer.boundR * 4.2 + 1.0)));
          proj[i] = {
            idx: i,
            el: a[0],
            x: ox + x1 * scale * persp,
            y: oy - y2 * scale * persp,
            z: z2,
            r: radius,
            style,
            fog
          };
        }

        // Build depth-sorted draw primitives (bonds + atoms)
        const items = [];
        for (let b = 0; b < bonds.length; b++) {
          const [i, j, order] = bonds[b];
          if (!proj[i] || !proj[j]) continue;
          items.push({ kind: 'bond', i, j, order: order || 1, z: (proj[i].z + proj[j].z) * 0.5 - 0.05 });
        }
        for (let i = 0; i < proj.length; i++) {
          items.push({ kind: 'atom', i, z: proj[i].z });
        }
        items.sort((a, b) => a.z - b.z);

        function drawCylLine(x1, y1, x2, y2, w, color, dashed) {
          ctx.save();
          ctx.lineCap = 'round';
          if (dashed) ctx.setLineDash([4, 3]);
          ctx.strokeStyle = color;
          ctx.lineWidth = w;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          ctx.restore();
        }

        for (const it of items) {
          if (it.kind === 'bond') {
            const p1 = proj[it.i];
            const p2 = proj[it.j];
            const dx = p2.x - p1.x;
            const dy = p2.y - p1.y;
            const len = Math.hypot(dx, dy) || 1;
            const nx = -dy / len;
            const ny = dx / len;
            const mx = (p1.x + p2.x) * 0.5;
            const my = (p1.y + p2.y) * 0.5;
            const baseW = Math.max(1.5, Math.min(5.0, (p1.r + p2.r) * 0.24));
            const alpha = 1.0 - ((p1.fog + p2.fog) * 0.45);
            ctx.globalAlpha = Math.max(0.45, alpha);

            if (it.order === 2) {
              const off = baseW * 0.78;
              drawCylLine(p1.x + nx * off, p1.y + ny * off, p2.x + nx * off, p2.y + ny * off, baseW * 0.72, '#475569', false);
              drawCylLine(p1.x - nx * off, p1.y - ny * off, p2.x - nx * off, p2.y - ny * off, baseW * 0.72, '#475569', false);
            } else if (it.order === 3) {
              const off = baseW * 0.95;
              drawCylLine(p1.x, p1.y, p2.x, p2.y, baseW * 0.62, '#334155', false);
              drawCylLine(p1.x + nx * off, p1.y + ny * off, p2.x + nx * off, p2.y + ny * off, baseW * 0.55, '#64748b', false);
              drawCylLine(p1.x - nx * off, p1.y - ny * off, p2.x - nx * off, p2.y - ny * off, baseW * 0.55, '#64748b', false);
            } else if (it.order === 4) {
              const off = baseW * 0.72;
              drawCylLine(p1.x + nx * off * 0.5, p1.y + ny * off * 0.5, p2.x + nx * off * 0.5, p2.y + ny * off * 0.5, baseW * 0.85, '#475569', false);
              drawCylLine(p1.x - nx * off * 0.9, p1.y - ny * off * 0.9, p2.x - nx * off * 0.9, p2.y - ny * off * 0.9, baseW * 0.60, '#64748b', true);
            } else {
              // Two-tone split single bond matching atom CPK colors
              drawCylLine(p1.x, p1.y, mx, my, baseW, p1.style.fill, false);
              drawCylLine(mx, my, p2.x, p2.y, baseW, p2.style.fill, false);
              // Subtle specular highlight ridge
              drawCylLine(p1.x + nx * baseW * 0.18, p1.y + ny * baseW * 0.18, p2.x + nx * baseW * 0.18, p2.y + ny * baseW * 0.18, Math.max(0.7, baseW * 0.25), 'rgba(255,255,255,0.45)', false);
            }
            ctx.globalAlpha = 1.0;
          } else {
            const p = proj[it.i];
            const grad = ctx.createRadialGradient(
              p.x - p.r * 0.34, p.y - p.r * 0.36, p.r * 0.08,
              p.x, p.y, p.r
            );
            grad.addColorStop(0.0, p.style.hi);
            grad.addColorStop(0.45, p.style.fill);
            grad.addColorStop(1.0, p.style.rim);

            ctx.globalAlpha = Math.max(0.55, 1.0 - p.fog * 0.55);
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
            ctx.fillStyle = grad;
            ctx.fill();
            ctx.lineWidth = 0.85;
            ctx.strokeStyle = 'rgba(15,23,42,0.28)';
            ctx.stroke();

            if (viewer.showLabels && p.r >= 7.5 && p.el !== 'H') {
              ctx.fillStyle = (p.el === 'S' || p.el === 'H') ? '#0f172a' : '#ffffff';
              ctx.font = '600 ' + Math.round(Math.max(8, Math.min(11, p.r * 0.85))) + 'px Inter,sans-serif';
              ctx.textAlign = 'center';
              ctx.textBaseline = 'middle';
              ctx.fillText(p.el, p.x, p.y + 0.5);
            }
            ctx.globalAlpha = 1.0;
          }
        }
      }

      function attachMolCanvasEvents(viewer) {
        const c = viewer.canvas;
        let dragging = false;
        let lx = 0, ly = 0;
        c.addEventListener('pointerdown', (e) => {
          dragging = true;
          lx = e.clientX;
          ly = e.clientY;
          viewer.userDragging = true;
          c.setPointerCapture(e.pointerId);
        });
        c.addEventListener('pointermove', (e) => {
          if (!dragging) return;
          const dx = e.clientX - lx;
          const dy = e.clientY - ly;
          lx = e.clientX;
          ly = e.clientY;
          viewer.rotY += dx * 0.012;
          viewer.rotX = Math.max(-1.45, Math.min(1.45, viewer.rotX + dy * 0.012));
          drawMolecule3D(viewer);
        });
        function endDrag() { dragging = false; viewer.userDragging = false; }
        c.addEventListener('pointerup', endDrag);
        c.addEventListener('pointercancel', endDrag);
        c.addEventListener('wheel', (e) => {
          e.preventDefault();
          viewer.zoom = Math.max(0.55, Math.min(2.4, viewer.zoom * (e.deltaY < 0 ? 1.09 : 0.92)));
          drawMolecule3D(viewer);
        }, { passive: false });
        c.addEventListener('dblclick', () => {
          viewer.rotX = 0.32;
          viewer.rotY = 0.55;
          viewer.zoom = 1.0;
          drawMolecule3D(viewer);
        });
      }

      function formatMolWeight(mw) {
        if (!mw || mw <= 0) return 'Macro-scale';
        if (mw >= 10000) return (mw / 1000).toFixed(1) + ' kDa';
        return mw.toFixed(2) + ' g/mol';
      }

      function openMoleculeModal(entry) {
        const modal = document.getElementById('molModal');
        const m = entry.mol;
        document.getElementById('molModalTitle').textContent = m.name;
        const badge = document.getElementById('molModalBadge');
        badge.textContent = m.schematic_3d ? 'schematic_3d · macromolecule' : 'RDKit 2D + 3D Conformer';
        badge.className = m.schematic_3d
          ? 'px-2 py-0.5 rounded-full text-[10px] font-medium mono bg-violet-50 text-violet-700 border border-violet-200'
          : 'px-2 py-0.5 rounded-full text-[10px] font-medium mono bg-sky-50 text-sky-700 border border-sky-200';
        document.getElementById('molModalMeta').textContent =
          entry.role + ' · ' + m.formula + ' · ' + formatMolWeight(m.mw) + ' · ' + (m.struct_3d.atoms || []).length + ' nodes';
        document.getElementById('molModal2D').innerHTML = m.svg_2d;
        document.getElementById('molModalNote').textContent = m.note || '';
        document.getElementById('molModalSmiles').textContent = m.smiles ? ('Canonical SMILES: ' + m.smiles) : 'Macromolecule coarse-grained 3D fold representation (no small-molecule SMILES)';

        modal.classList.remove('hidden');
        const canvas = document.getElementById('molModal3DCanvas');
        const freshCanvas = canvas.cloneNode(true);
        canvas.parentNode.replaceChild(freshCanvas, canvas);
        activeModalViewer = {
          canvas: freshCanvas,
          struct3d: m.struct_3d,
          boundR: computeBoundsRadius(m.struct_3d),
          rotX: 0.30,
          rotY: 0.55,
          zoom: 1.05,
          spin: modalSpin,
          showLabels: modalShowLabels,
          userDragging: false
        };
        attachMolCanvasEvents(activeModalViewer);
        drawMolecule3D(activeModalViewer);
      }

      function resizeAllMolCanvases() {
        for (const v of activeMolViewers) drawMolecule3D(v);
        if (activeModalViewer) drawMolecule3D(activeModalViewer);
      }

      function renderAllMol3D(dtSec) {
        if (activeTab === 'molecules') {
          for (const v of activeMolViewers) {
            if (molAutoSpin && v.spin && !v.userDragging && dtSec > 0) {
              v.rotY += dtSec * 0.55;
            }
            drawMolecule3D(v);
          }
        }
        if (activeModalViewer && !document.getElementById('molModal').classList.contains('hidden')) {
          if (modalSpin && !activeModalViewer.userDragging && dtSec > 0) {
            activeModalViewer.rotY += dtSec * 0.55;
          }
          drawMolecule3D(activeModalViewer);
        }
      }

      function focusMoleculeInGallery(molId) {
        const molTabBtn = document.querySelector('.tab-btn[data-tab="molecules"]');
        if (molTabBtn) molTabBtn.click();
        const card = document.querySelector('[data-mol-card="' + molId + '"]');
        if (card) {
          card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          card.classList.add('mol-card-highlight');
          setTimeout(() => card.classList.remove('mol-card-highlight'), 1400);
        }
      }

      function refreshProtocolMolecules() {
        const entries = resolveActiveProtocolMolecules();
        const countStr = String(entries.length);
        const badge = document.getElementById('molCountBadge');
        const leftCount = document.getElementById('leftMolCount');
        const summary = document.getElementById('molGallerySummary');
        if (badge) badge.textContent = countStr;
        if (leftCount) leftCount.textContent = countStr;
        if (summary) {
          const nRdkit = entries.filter(e => !e.mol.schematic_3d).length;
          const nMacro = entries.length - nRdkit;
          summary.textContent = entries.length + ' species (' + nRdkit + ' RDKit 2D+3D · ' + nMacro + ' schematic 3D)';
        }

        // 1. Left column compact clickable 2D thumbnail chips
        const chipsEl = document.getElementById('leftMolChips');
        if (chipsEl) {
          chipsEl.innerHTML = '';
          for (const entry of entries) {
            const m = entry.mol;
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'inline-flex items-center gap-1.5 pl-1 pr-2 py-0.5 rounded-lg border border-slate-200 bg-slate-50/70 hover:bg-sky-50 hover:border-sky-300 transition-colors cursor-pointer max-w-full';
            btn.title = m.name + ' (' + entry.role + ') — Click for 2D & 3D view';
            btn.innerHTML =
              '<span class="w-7 h-5 rounded bg-white border border-slate-200/80 overflow-hidden flex items-center justify-center shrink-0">' + m.svg_2d + '</span>' +
              '<span class="text-[11px] font-medium text-slate-700 truncate max-w-[130px]">' + m.name.split(' (')[0] + '</span>';
            btn.addEventListener('click', () => focusMoleculeInGallery(entry.id));
            chipsEl.appendChild(btn);
          }
        }

        // 2. Right column Molecules (2D & 3D) gallery cards
        const grid = document.getElementById('molCardsGrid');
        if (!grid) return;
        grid.innerHTML = '';
        activeMolViewers = [];

        for (const entry of entries) {
          const m = entry.mol;
          const card = document.createElement('div');
          card.dataset.molCard = entry.id;
          card.className = 'rounded-xl border border-slate-200 bg-white overflow-hidden shadow-xs flex flex-col transition-shadow';

          const badgeHtml = m.schematic_3d
            ? '<span class="px-1.5 py-0.5 rounded text-[9.5px] font-medium mono bg-violet-50 text-violet-700 border border-violet-200/80 shrink-0">schematic_3d</span>'
            : '<span class="px-1.5 py-0.5 rounded text-[9.5px] font-medium mono bg-emerald-50 text-emerald-700 border border-emerald-200/80 shrink-0">RDKit 2D+3D</span>';

          card.innerHTML =
            '<div class="px-3 py-2 border-b border-slate-100 bg-slate-50/70 flex items-center justify-between gap-2">' +
              '<div class="min-w-0">' +
                '<div class="text-xs font-semibold text-slate-900 truncate" title="' + m.name + '">' + m.name + '</div>' +
                '<div class="text-[10.5px] text-slate-500 truncate">' + entry.role + ' · <span class="mono text-slate-400">' + entry.source + '</span></div>' +
              '</div>' +
              badgeHtml +
            '</div>' +
            '<div class="p-2.5 grid grid-cols-2 gap-2.5">' +
              '<div class="flex flex-col gap-1">' +
                '<div class="flex items-center justify-between text-[10px] font-medium text-slate-400 uppercase tracking-wider px-0.5"><span>2D Structure</span><span class="mono">' + (m.schematic_3d ? 'Schematic' : 'Skeletal') + '</span></div>' +
                '<div class="mol-2d-tile h-[148px] rounded-lg border border-slate-200/90 bg-white p-1.5 flex items-center justify-center overflow-hidden">' + m.svg_2d + '</div>' +
              '</div>' +
              '<div class="flex flex-col gap-1">' +
                '<div class="flex items-center justify-between text-[10px] font-medium text-slate-400 uppercase tracking-wider px-0.5">' +
                  '<span class="whitespace-nowrap">3D View</span>' +
                  '<div class="flex items-center gap-1">' +
                    '<button type="button" class="mol-btn-spin px-1 py-0 rounded border border-slate-200 bg-white text-slate-600 hover:text-slate-900 text-[9.5px] cursor-pointer" title="Toggle spin">Spin</button>' +
                    '<button type="button" class="mol-btn-reset px-1 py-0 rounded border border-slate-200 bg-white text-slate-600 hover:text-slate-900 text-[9.5px] cursor-pointer" title="Reset view">Reset</button>' +
                    '<button type="button" class="mol-btn-expand px-1 py-0 rounded border border-sky-200 bg-sky-50 text-sky-700 hover:bg-sky-100 text-[9.5px] cursor-pointer" title="Expand 2D & 3D">Zoom</button>' +
                  '</div>' +
                '</div>' +
                '<div class="h-[148px] rounded-lg border border-slate-200/90 bg-slate-50 overflow-hidden relative">' +
                  '<canvas class="mol-3d-canvas"></canvas>' +
                '</div>' +
              '</div>' +
            '</div>' +
            '<div class="px-3 py-2 border-t border-slate-100 bg-slate-50/40 flex items-center justify-between gap-2 text-[10.5px]">' +
              '<div class="mono text-slate-600 truncate"><span class="font-semibold text-slate-800">' + m.formula + '</span> · ' + formatMolWeight(m.mw) + '</div>' +
              (m.smiles
                ? '<div class="mono text-[10px] text-slate-400 truncate max-w-[165px]" title="SMILES: ' + m.smiles + '">' + m.smiles + '</div>'
                : '<div class="text-[10px] text-slate-400 shrink-0" title="' + m.note + '">3D fold</div>') +
            '</div>';

          grid.appendChild(card);

          const canvas = card.querySelector('.mol-3d-canvas');
          const viewer = {
            id: entry.id,
            canvas,
            struct3d: m.struct_3d,
            boundR: computeBoundsRadius(m.struct_3d),
            rotX: 0.32,
            rotY: 0.55 + (activeMolViewers.length * 0.45),
            zoom: 1.0,
            spin: true,
            showLabels: false,
            userDragging: false
          };
          attachMolCanvasEvents(viewer);
          card.querySelector('.mol-btn-spin').addEventListener('click', (e) => {
            viewer.spin = !viewer.spin;
            e.currentTarget.classList.toggle('bg-slate-900', viewer.spin);
            e.currentTarget.classList.toggle('text-white', viewer.spin);
          });
          card.querySelector('.mol-btn-reset').addEventListener('click', () => {
            viewer.rotX = 0.32; viewer.rotY = 0.55; viewer.zoom = 1.0;
            drawMolecule3D(viewer);
          });
          card.querySelector('.mol-btn-expand').addEventListener('click', () => openMoleculeModal(entry));
          activeMolViewers.push(viewer);
          drawMolecule3D(viewer);
        }
      }

      // Wire molecule panel & modal controls
      document.getElementById('btnOpenMoleculesTab').addEventListener('click', () => {
        const molTabBtn = document.querySelector('.tab-btn[data-tab="molecules"]');
        if (molTabBtn) molTabBtn.click();
      });
      document.getElementById('btnToggleMolSpin').addEventListener('click', (e) => {
        molAutoSpin = !molAutoSpin;
        e.currentTarget.textContent = molAutoSpin ? 'Auto-Spin: On' : 'Auto-Spin: Off';
        e.currentTarget.classList.toggle('active', molAutoSpin);
      });
      document.getElementById('btnResetAllMol3D').addEventListener('click', () => {
        for (const v of activeMolViewers) {
          v.rotX = 0.32; v.rotY = 0.55; v.zoom = 1.0;
          drawMolecule3D(v);
        }
      });
      document.getElementById('btnCloseMolModal').addEventListener('click', () => {
        document.getElementById('molModal').classList.add('hidden');
        activeModalViewer = null;
      });
      document.getElementById('molModal').addEventListener('click', (e) => {
        if (e.target.id === 'molModal') {
          document.getElementById('molModal').classList.add('hidden');
          activeModalViewer = null;
        }
      });
      document.getElementById('btnMolModalLabels').addEventListener('click', (e) => {
        modalShowLabels = !modalShowLabels;
        e.currentTarget.textContent = modalShowLabels ? 'Labels: On' : 'Labels: Off';
        if (activeModalViewer) {
          activeModalViewer.showLabels = modalShowLabels;
          drawMolecule3D(activeModalViewer);
        }
      });
      document.getElementById('btnMolModalSpin').addEventListener('click', (e) => {
        modalSpin = !modalSpin;
        e.currentTarget.classList.toggle('active', modalSpin);
      });
      document.getElementById('btnMolModalReset').addEventListener('click', () => {
        if (activeModalViewer) {
          activeModalViewer.rotX = 0.30; activeModalViewer.rotY = 0.55; activeModalViewer.zoom = 1.05;
          drawMolecule3D(activeModalViewer);
        }
      });

      function tickMolecules(nowMs) {
        const dtSec = Math.min(0.05, Math.max(0.0, (nowMs - lastMolAnimMs) / 1000.0));
        lastMolAnimMs = nowMs;
        if (activeTab === 'molecules' || (activeModalViewer && !document.getElementById('molModal').classList.contains('hidden'))) {
          renderAllMol3D(dtSec);
        }
        requestAnimationFrame(tickMolecules);
      }
      requestAnimationFrame(tickMolecules);

      // Initialize studio
      loadHistoryFromStorage();
      populateProtocolDropdown();
      loadProtocol(activeProto);
      recordRolloutToLedger(false);
      updateHistoryBadge();
      checkLocalServerHealth();
      requestAnimationFrame(tick);
    })();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Auto-Lab 55-Protocol WebGL2 PBR 3D Sim-to-Real Studio.")
    parser.add_argument("--ledger", type=str, default="", help="Optional path to precomputed JSON ledger.")
    args = parser.parse_args()

    if args.ledger and Path(args.ledger).exists():
        ledger = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
    else:
        ledger = simulate_all_protocols_catalog(mc_trials=32, seed=2026)

    ledger["world_model_calibration"] = build_studio_world_model_calibration()
    ledger["molecule_registry"] = build_molecule_registry()
    compact_json = json.dumps(ledger, separators=(",", ":"))
    html_out = HTML_TEMPLATE.replace("__EMBEDDED_LEDGER_JSON__", compact_json)

    for rel_dir in (("docs", "sim_studio"), ("site", "sim")):
        out_dir = REPO_ROOT.joinpath(*rel_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "index.html"
        out_file.write_text(html_out, encoding="utf-8")
        print(
            f"[Studio Builder] Generated {out_file} "
            f"({out_file.stat().st_size / 1024:.1f} KB) with {ledger['total_protocols']} protocols."
        )


if __name__ == "__main__":
    main()
