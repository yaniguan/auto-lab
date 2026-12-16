import AutoLabLean.ProtocolDSL
/-!
# AutoLabLean.Protocols: Canonical Wet-Lab & Microplate Protocols in Native Lean 4 `LabDSL`

Authors 7 real Auto-Lab protocols (6 production protocols + 1 shear-damage defect witness)
natively in `LabDSL` and verifies all 4 `FuzzyVerdict` branches, femtomole solute tracking,
contextual fuzzy meet (`⊓`), and `α*` binary-search narrowing at compile time via `#guard`.
-/

namespace AutoLabLean.Protocols

open AutoLabLean.FuzzyIR
open AutoLabLean.ProtocolDSL

/-- 1. Opentrons 2-Fold Serial Dilution (`examples/opentrons/dilution_series.yaml`)
    8-well row-A 2-fold dye serial dilution in a 96-well flat-bottom plate (`360 µL` capacity)
    with `±1.5%` (`1,500 nL` on `100 µL`) compounding pipette tolerance and `2 µmol`
    (`2 × 10⁹ fmol`) tracked dye solute mass. -/
def opentronsDilutionSeries : FuzzyProgram :=
  lab_protocol "Opentrons_RowA_8Well_2Fold_Serial_Dilution"
    with_wells [
      { wellId := 0, name := "reservoir_A1_dye",    initVolNl := 2000000, deadVolNl := 200000, capVolNl := 15000000, initSoluteFmol := 2000000000 },
      { wellId := 1, name := "reservoir_A2_buffer", initVolNl := 5000000, deadVolNl := 200000, capVolNl := 15000000, initSoluteFmol := 0 },
      { wellId := 2, name := "plate_A1",            initVolNl := 0,       deadVolNl := 0,      capVolNl := 360000 },
      { wellId := 3, name := "plate_A2",            initVolNl := 0,       deadVolNl := 0,      capVolNl := 360000 },
      { wellId := 4, name := "plate_A3",            initVolNl := 0,       deadVolNl := 0,      capVolNl := 360000 },
      { wellId := 5, name := "plate_A4",            initVolNl := 0,       deadVolNl := 0,      capVolNl := 360000 },
      { wellId := 6, name := "plate_A5",            initVolNl := 0,       deadVolNl := 0,      capVolNl := 360000 },
      { wellId := 7, name := "plate_A6",            initVolNl := 0,       deadVolNl := 0,      capVolNl := 360000 },
      { wellId := 8, name := "plate_A7",            initVolNl := 0,       deadVolNl := 0,      capVolNl := 360000 },
      { wellId := 9, name := "plate_A8",            initVolNl := 0,       deadVolNl := 0,      capVolNl := 360000 }
    ]
    do_steps [
      xfer 1 -> 2 vol crisp(100000) pipTol 1500,
      xfer 1 -> 3 vol crisp(100000) pipTol 1500,
      xfer 1 -> 4 vol crisp(100000) pipTol 1500,
      xfer 1 -> 5 vol crisp(100000) pipTol 1500,
      xfer 1 -> 6 vol crisp(100000) pipTol 1500,
      xfer 1 -> 7 vol crisp(100000) pipTol 1500,
      xfer 1 -> 8 vol crisp(100000) pipTol 1500,
      xfer 1 -> 9 vol crisp(100000) pipTol 1500,
      xfer 0 -> 2 vol crisp(100000) pipTol 1500,
      mix_well 2 shear ~gently strokes crisp(3),
      xfer 2 -> 3 vol crisp(100000) pipTol 1500,
      mix_well 3 shear ~gently strokes crisp(3),
      xfer 3 -> 4 vol crisp(100000) pipTol 1500,
      mix_well 4 shear ~gently strokes crisp(3),
      xfer 4 -> 5 vol crisp(100000) pipTol 1500,
      mix_well 5 shear ~gently strokes crisp(3),
      xfer 5 -> 6 vol crisp(100000) pipTol 1500,
      mix_well 6 shear ~gently strokes crisp(3),
      xfer 6 -> 7 vol crisp(100000) pipTol 1500,
      mix_well 7 shear ~gently strokes crisp(3),
      xfer 7 -> 8 vol crisp(100000) pipTol 1500,
      mix_well 8 shear ~gently strokes crisp(3),
      xfer 8 -> 9 vol crisp(100000) pipTol 1500,
      mix_well 9 shear ~gently strokes crisp(3),
      incubate_well 9 at ~roomTemp for crisp(5) evapRate 0
    ]

/-- 2. IC50 384-Well Microplate Serial Dilution (`examples/twins/ic50_384well_serial_dilution.json`)
    `30 µL` (`30,000 nL`) 2-fold drug titration across `P21..P24` (`112 µL` 384-well cap)
    with `6`-cycle gentle cell-safe mixing, `120 min` `~body37C` incubation, and luminescence
    plate-reader modal guard. -/
def ic50Microplate384SerialDilution : FuzzyProgram :=
  lab_protocol "IC50_384Well_Microplate_Serial_Dilution"
    with_wells [
      { wellId := 0, name := "reservoir_media_diluent", initVolNl := 1000000, deadVolNl := 50000, capVolNl := 5000000, initSoluteFmol := 0 },
      { wellId := 1, name := "reservoir_drug_compound", initVolNl := 500000,  deadVolNl := 50000, capVolNl := 2000000, initSoluteFmol := 500000000 },
      { wellId := 2, name := "plate1_P21",              initVolNl := 0,       deadVolNl := 0,     capVolNl := 112000,  fragility := .fragileGenomicOrCell },
      { wellId := 3, name := "plate1_P22",              initVolNl := 0,       deadVolNl := 0,     capVolNl := 112000,  fragility := .fragileGenomicOrCell },
      { wellId := 4, name := "plate1_P23",              initVolNl := 0,       deadVolNl := 0,     capVolNl := 112000,  fragility := .fragileGenomicOrCell },
      { wellId := 5, name := "plate1_P24",              initVolNl := 0,       deadVolNl := 0,     capVolNl := 112000,  fragility := .fragileGenomicOrCell }
    ]
    do_steps [
      xfer 0 -> 2 vol crisp(30000) pipTol 600,
      xfer 0 -> 3 vol crisp(30000) pipTol 600,
      xfer 0 -> 4 vol crisp(30000) pipTol 600,
      xfer 0 -> 5 vol crisp(30000) pipTol 600,
      xfer 1 -> 2 vol crisp(30000) pipTol 600,
      mix_well 2 shear ~gently strokes crisp(6),
      xfer 2 -> 3 vol crisp(30000) pipTol 600,
      mix_well 3 shear ~gently strokes crisp(6),
      xfer 3 -> 4 vol crisp(30000) pipTol 600,
      mix_well 4 shear ~gently strokes crisp(6),
      xfer 4 -> 5 vol crisp(30000) pipTol 600,
      mix_well 5 shear ~gently strokes crisp(6),
      incubate_well 5 at ~body37C for tol(7200 +- 120) evapRate 500,
      observe_until 5 phenom "luminescence_endpoint_stable" sensor "plate_reader_luminescence"
        window trap(5, 10, 20, 30; "lum_read_window") cutoff 60
    ]

/-- 3. WLP-106 Pierce Silver Stain (`protocol_106.txt`)
    Combines tight tolerances (`"for exactly 1 min"`), wide asymmetric chemical-invariance slack
    (`"30 min (5 min to overnight)"` -> `57,534 s` total scheduler slack), `~immediately` quench
    deadlines, and an open-world RGB camera modal guard (`"until protein bands appear"`). -/
def wlp106PierceSilverStain : FuzzyProgram :=
  lab_protocol "WLP_106_Pierce_Silver_Stain"
    with_wells [
      { wellId := 0, name := "sensitizer_stock", initVolNl := 30000000, deadVolNl := 500000, capVolNl := 50000000, initSoluteFmol := 300000000 },
      { wellId := 1, name := "developer_stock",  initVolNl := 30000000, deadVolNl := 500000, capVolNl := 50000000, initSoluteFmol := 600000000 },
      { wellId := 2, name := "stop_5pct_AcOH",   initVolNl := 30000000, deadVolNl := 500000, capVolNl := 50000000 },
      { wellId := 3, name := "gel_tray",         initVolNl := 5000000,  deadVolNl := 100000, capVolNl := 120000000, fragility := .proteinComplex }
    ]
    do_steps [
      xfer 0 -> 3 vol tol(25000000 +- 250000) pipTol 50000,
      incubate_well 3 at ~roomTemp for trap(58, 60, 60, 62; "exactly_1min") evapRate 500,
      incubate_well 3 at ~roomTemp for trap(300, 1800, 1800, 57600; "30min[5m..overnight]") evapRate 500,
      xfer_quench 1 -> 3 vol crisp(25000000) lag ~immediately deadline 20,
      observe_until 3 phenom "protein_bands_optimal_intensity" sensor "gel_tray_camera_rgb"
        window trap(30, 120, 180, 180; "bands_2_to_3_min") cutoff 180,
      xfer_quench 2 -> 3 vol crisp(25000000) lag ~immediately deadline 15,
      incubate_well 3 at ~roomTemp for ~brieflyWash evapRate 500
    ]

/-- 4a. WLP-103 Chlorella Genomic DNA Isolation (`protocol_103.txt` — Certified Gentle Protocol)
    Demonstrates contextual fuzzy meet `(~brieflyDry ⊓ trap(600, 600, 900, 900; "(10-15min)"))`,
    `~dropwise` TE buffer addition, and low-shear `~gently` mixing preserving high-molecular-weight
    genomic DNA (`.fragileGenomicOrCell`, `maxShear = 350 s⁻¹`). -/
def wlp103ChlorellaGenomicDnaIsolation : FuzzyProgram :=
  lab_protocol "WLP_103_Chlorella_Genomic_DNA_Isolation"
    with_wells [
      { wellId := 0, name := "ethanol_70pct_wash",     initVolNl := 5000000, deadVolNl := 100000, capVolNl := 15000000 },
      { wellId := 1, name := "te_resuspension_buffer", initVolNl := 2000000, deadVolNl := 50000,  capVolNl := 5000000 },
      { wellId := 2, name := "chlorella_gdna_tube",    initVolNl := 150000,  deadVolNl := 20000,  capVolNl := 15000000,
        initSoluteFmol := 800000, fragility := .fragileGenomicOrCell }
    ]
    do_steps [
      xfer 0 -> 2 vol tol(1000000 +- 20000) pipTol 10000,
      mix_well 2 shear ~gently strokes trap(3, 4, 5, 6; "gentle_wash_inversion"),
      incubate_well 2 at ~roomTemp for (~brieflyDry ⊓ trap(600, 600, 900, 900; "(10-15min)")) evapRate 1200,
      xfer_quench 1 -> 2 vol tol(200000 +- 5000) lag ~dropwise deadline 150,
      mix_well 2 shear ~gently strokes trap(4, 6, 8, 10; "wide_bore_gentle_resuspend")
    ]

/-- 4b. WLP-103 Genomic DNA Vigorous Vortex Defect Witness (`NECESSARILY_UNSAFE`)
    Vortexing `.fragileGenomicOrCell` cargo `~vigorously` (`1,200..1,800 s⁻¹ > 350 s⁻¹`) is
    statically rejected even at the `1`-cut core (`Π(Safe) = 0`). -/
def wlp103ChlorellaVigorousShearBug : FuzzyProgram :=
  lab_protocol "WLP_103_Chlorella_Genomic_DNA_Vortex_Bug"
    with_wells [
      { wellId := 0, name := "chlorella_gdna_tube", initVolNl := 3500000, deadVolNl := 50000, capVolNl := 15000000,
        initSoluteFmol := 800000, fragility := .fragileGenomicOrCell }
    ]
    do_steps [
      mix_well 0 shear ~vigorously strokes trap(5, 8, 10, 12; "vigorous_vortex")
    ]

/-- 5. Recombinant Protein Expression & Cold-Room Ni-NTA Affinity Purification
    Enforces an optical-density modal guard (`observe_until` `"OD600_0.6_to_0.8"` on
    `"od600_turbidity_probe"`) prior to IPTG induction, followed by `~onIce` harvest,
    `~dropwise` imidazole elution, and `~coldRoom` protein equilibration. -/
def recombinantProteinNiNtaPurification : FuzzyProgram :=
  lab_protocol "Recombinant_Protein_Expression_NiNTA_Purification"
    with_wells [
      { wellId := 0, name := "iptg_inducer_stock",       initVolNl := 1000000,  deadVolNl := 50000,  capVolNl := 2000000,  initSoluteFmol := 1000000000 },
      { wellId := 1, name := "imidazole_elution_buffer", initVolNl := 5000000,  deadVolNl := 100000, capVolNl := 15000000, initSoluteFmol := 2500000000 },
      { wellId := 2, name := "ecoli_expression_culture", initVolNl := 10000000, deadVolNl := 500000, capVolNl := 50000000, fragility := .fragileGenomicOrCell },
      { wellId := 3, name := "ni_nta_elution_column",    initVolNl := 100000,   deadVolNl := 20000,  capVolNl := 5000000,  fragility := .proteinComplex }
    ]
    do_steps [
      incubate_well 2 at ~body37C for trap(5400, 7200, 9000, 10800; "pre_induction_growth") evapRate 1000,
      observe_until 2 phenom "OD600_0.6_to_0.8" sensor "od600_turbidity_probe"
        window trap(1800, 3600, 5400, 7200; "mid_log_od600_window") cutoff 9000,
      xfer_quench 0 -> 2 vol tol(100000 +- 2000) lag ~immediately deadline 60,
      mix_well 2 shear ~gently strokes trap(4, 5, 6, 8; "gentle_iptg_induction_mix"),
      incubate_well 2 at ~onIce for trap(600, 900, 1200, 1800; "chilled_harvest_hold") evapRate 100,
      xfer 2 -> 3 vol tol(1000000 +- 10000) pipTol 5000,
      xfer_quench 1 -> 3 vol tol(500000 +- 5000) lag ~dropwise deadline 180,
      incubate_well 3 at ~coldRoom for trap(900, 1800, 2700, 3600; "cold_room_ni_nta_elution") evapRate 200,
      mix_well 3 shear ~gently strokes trap(3, 4, 5, 6; "eluate_homogenize")
    ]

/-- 6. Unsealed 96-Well Overnight Enzyme Assay (`CORE_SAFE_NEEDS_NARROWING` Auto-Repair Witness)
    At `1`-cut core (`12..14 h`), `1,500 nL/h` unsealed evaporation leaves `≥ 24,000 nL ≥ 20,000 nL`
    dead volume (`Π(Safe) = 1`), whereas at `0`-cut upper tail (`18 h`), evaporation leaves
    `18,000 nL < 20,000 nL` (`N(Safe) = 0.666`, minimal safe cut `α* = 334‰`). -/
def unsealedOvernightEnzymeAssay : FuzzyProgram :=
  lab_protocol "Unsealed_96Well_Overnight_Enzyme_Assay"
    with_wells [
      { wellId := 0, name := "assay_well_A1", initVolNl := 45000, deadVolNl := 20000, capVolNl := 300000,
        initSoluteFmol := 450000, sealed := false, fragility := .proteinComplex }
    ]
    do_steps [
      mix_well 0 shear ~gently strokes trap(3, 4, 5, 6; "3-5_gentle_strokes"),
      incubate_well 0 at ~body37C for ~overnight evapRate 1500
    ]

/-- Canonical corpus list of all 6 valid production Lean `LabDSL` protocols. -/
def canonicalProtocolCorpus : List FuzzyProgram :=
  [ opentronsDilutionSeries,
    ic50Microplate384SerialDilution,
    wlp106PierceSilverStain,
    wlp103ChlorellaGenomicDnaIsolation,
    recombinantProteinNiNtaPurification,
    unsealedOvernightEnzymeAssay ]

/-! ## Compile-Time Kernel `#guard` Verification Across All 6+ Protocols & 4 Verdict Regimes -/

-- 1. Opentrons 8-well 2-fold serial dilution passes `0`-cut necessity verification with positive femtomole solute bounds in `plate_A8`
#guard match compileAndVerifyFuzzyIR {} opentronsDilutionSeries with
  | .necessarilySafe hal slack => hal.length == 25 && slack == 0
  | _ => false

#guard match runAtAlpha 0 {} opentronsDilutionSeries with
  | .ok st =>
    match lookupFuzzyWell st 9 with
    | some ws9 => ws9.soluteFmol.lo > 0 && ws9.soluteFmol.lo ≤ ws9.soluteFmol.hi
    | none => false
  | .error _ => false

-- 2. IC50 384-well titration requires luminescence plate reader; with sensor mounted it certifies `NECESSARILY_SAFE`
#guard match compileAndVerifyFuzzyIR {} ic50Microplate384SerialDilution with
  | .epistemicSensorRequired _ => true
  | _ => false

#guard match compileAndVerifyFuzzyIR { availableSensors := ["plate_reader_luminescence"] } ic50Microplate384SerialDilution with
  | .necessarilySafe hal slack => hal.length == 14 && slack == 265
  | _ => false

-- 3. WLP-106 Pierce Silver Stain enforces RGB camera modal firewall and preserves `57,534 s` scheduler slack
#guard match compileAndVerifyFuzzyIR { availableSensors := [], humanWatchpoint := false } wlp106PierceSilverStain with
  | .epistemicSensorRequired _ => true
  | _ => false

#guard match compileAndVerifyFuzzyIR { availableSensors := ["gel_tray_camera_rgb"] } wlp106PierceSilverStain with
  | .necessarilySafe hal slack => hal.length == 7 && slack == 57534
  | _ => false

-- 4. WLP-103 Chlorella Genomic DNA Isolation: gentle protocol + contextual meet passes; vigorous vortexing is rejected (`Π = 0`)
#guard match compileAndVerifyFuzzyIR {} wlp103ChlorellaGenomicDnaIsolation with
  | .necessarilySafe hal slack => hal.length == 5 && slack == 300
  | _ => false

#guard match compileAndVerifyFuzzyIR {} wlp103ChlorellaVigorousShearBug with
  | .necessarilyUnsafe _ => true
  | _ => false

#guard (FuzzyVal.meet Lexicon.brieflyDry { suppLo := 600, coreLo := 600, coreHi := 900, suppHi := 900, label := "(10-15min)" }).isSome == true

#guard (FuzzyVal.meet Lexicon.brieflyDry (FuzzyVal.crisp 86400 "(24h)")).isNone == true

-- 5. Recombinant Protein Expression & Ni-NTA Purification enforces `OD600_0.6_to_0.8` optical density guard + cold-room elution
#guard match compileAndVerifyFuzzyIR {} recombinantProteinNiNtaPurification with
  | .epistemicSensorRequired _ => true
  | _ => false

#guard match compileAndVerifyFuzzyIR { availableSensors := ["od600_turbidity_probe"] } recombinantProteinNiNtaPurification with
  | .necessarilySafe hal slack => hal.length == 9 && slack == 14700
  | _ => false

-- 6. Unsealed 96-well overnight enzyme assay triggers `CORE_SAFE_NEEDS_NARROWING` with binary-search `α* = 334‰`
#guard match compileAndVerifyFuzzyIR {} unsealedOvernightEnzymeAssay with
  | .coreSafeNeedsNarrowing alphaStar _ narrowedHal => alphaStar == 334 && narrowedHal.length == 2
  | _ => false

end AutoLabLean.Protocols
