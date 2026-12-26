"""Chemically accurate 2D SVG and 3D coordinate registry for Auto-Lab Sim-to-Real Studio.

Provides build-time RDKit 2D skeletal depictions (MolDraw2DSVG) and 3D conformers
(ETKDGv3 + MMFF94/UFF optimization) for all small molecules, solvents, buffers,
salts, fluorophores, substrates, and organometallic catalysts used across the
55 Studio protocols, plus scientifically accurate 2D schematic SVGs and 3D
coarse-grained structural models (explicitly tagged schematic_3d=True) for
macromolecules and biological reagents.
"""

from __future__ import annotations

import math
import re
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D


# ---------------------------------------------------------------------------
# Small molecules, solvents, buffers, salts, dyes, substrates, catalysts
# Every SMILES below is verified with RDKit at build time.
# ---------------------------------------------------------------------------
SMALL_MOLECULE_SPECS: dict[str, dict[str, Any]] = {
    "water": {
        "name": "Water (Nuclease-Free)",
        "category": "small_molecule",
        "role": "Solvent",
        "smiles": "O",
        "note": "Ultrapure aqueous solvent",
    },
    "pbs_h2po4": {
        "name": "PBS Buffer (Phosphate Species)",
        "category": "buffer_salt",
        "role": "Buffer (pH 7.4)",
        "smiles": "OP(=O)(O)[O-]",
        "note": "Primary active buffering species: dihydrogen phosphate (H2PO4-) in 1x PBS",
    },
    "tris": {
        "name": "Tris Buffer (Tris Base)",
        "category": "buffer_salt",
        "role": "Buffer (pH 7.5-8.5)",
        "smiles": "NC(CO)(CO)CO",
        "note": "Primary active buffering species: tris(hydroxymethyl)aminomethane",
    },
    "edta": {
        "name": "EDTA (TE Buffer Chelator)",
        "category": "buffer_salt",
        "role": "Metal Chelator",
        "smiles": "OC(=O)CN(CCN(CC(=O)O)CC(=O)O)CC(=O)O",
        "note": "Divalent cation chelator in Tris-EDTA (TE) buffer",
    },
    "citrate": {
        "name": "Citrate / Citric Acid",
        "category": "buffer_salt",
        "role": "Elution Buffer / Reducing Agent",
        "smiles": "OC(=O)CC(O)(C(=O)O)CC(=O)O",
        "note": "Active species for pH 3.6 Protein-A elution and trisodium citrate AuNP capping",
    },
    "imidazole": {
        "name": "Imidazole",
        "category": "buffer_salt",
        "role": "IMAC Competitive Eluent",
        "smiles": "c1c[nH]cn1",
        "note": "His6-tag competitive eluent for Ni-NTA affinity chromatography (20-250 mM)",
    },
    "dmso": {
        "name": "Dimethyl Sulfoxide (DMSO)",
        "category": "small_molecule",
        "role": "Polar Aprotic Solvent",
        "smiles": "CS(=O)C",
        "note": "100% compound stock solvent",
    },
    "ethanol": {
        "name": "Ethanol",
        "category": "small_molecule",
        "role": "Volatile Wash Solvent",
        "smiles": "CCO",
        "note": "80% v/v nucleic acid bead wash solvent",
    },
    "glycerol": {
        "name": "Glycerol",
        "category": "small_molecule",
        "role": "Cryoprotectant / Viscous Matrix",
        "smiles": "OCC(O)CO",
        "note": "50% v/v enzyme storage and mastermix viscosity modifier",
    },
    "h2so4": {
        "name": "Sulfuric Acid (Stop Solution)",
        "category": "buffer_salt",
        "role": "Acid Stop / Quench",
        "smiles": "OS(=O)(=O)O",
        "note": "1-2 M H2SO4 colorimetric ELISA stop solution (450 nm)",
    },
    "hcl": {
        "name": "Hydrochloric Acid",
        "category": "buffer_salt",
        "role": "Acid Quench",
        "smiles": "Cl",
        "note": "Aqueous HCl kinetic quench acid",
    },
    "nh4cl": {
        "name": "Ammonium Chloride",
        "category": "buffer_salt",
        "role": "Aqueous Quench Salt",
        "smiles": "[NH4+].[Cl-]",
        "note": "Saturated aqueous NH4Cl reaction workup quench",
    },
    "k2co3": {
        "name": "Potassium Carbonate",
        "category": "buffer_salt",
        "role": "Inorganic Base",
        "smiles": "[K+].[K+].[O-]C(=O)[O-]",
        "note": "Base for Suzuki-Miyaura cross-coupling",
    },
    "guanidine_hcl": {
        "name": "Guanidine (Chaotropic Binding Salt)",
        "category": "buffer_salt",
        "role": "Chaotropic Binding Buffer",
        "smiles": "NC(=N)N",
        "note": "Primary chaotropic species in silica plasmid binding buffer",
    },
    "ascorbic_acid": {
        "name": "L-Ascorbic Acid",
        "category": "small_molecule",
        "role": "Mild Reducing Agent",
        "smiles": "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O",
        "note": "Seed-mediated gold nanoparticle (AuNP) growth reductant",
    },
    "tmb": {
        "name": "3,3',5,5'-Tetramethylbenzidine (TMB)",
        "category": "small_molecule",
        "role": "Chromogenic HRP Substrate",
        "smiles": "Cc1cc(-c2cc(C)c(N)c(C)c2)cc(C)c1N",
        "note": "HRP colorimetric substrate oxidized to diimine (450 nm after acid stop)",
    },
    "bca": {
        "name": "Bicinchoninic Acid (BCA)",
        "category": "small_molecule",
        "role": "Cu(I) Colorimetric Chelator",
        "smiles": "O=C(O)c1cc(-c2cc(C(=O)O)c3ccccc3n2)nc2ccccc12",
        "note": "Chelates reduced Cu+ to form purple 562 nm complex in BCA protein assay",
    },
    "coomassie_g250": {
        "name": "Coomassie Brilliant Blue G-250",
        "category": "small_molecule",
        "role": "Protein-Binding Dye (595 nm)",
        "smiles": "CCOc1ccc(Nc2ccc(C(=C3C=CC(=[N+](CC)Cc4cccc(S(=O)(=O)[O-])c4)C(C)=C3)c3ccc(N(CC)Cc4cccc(S(=O)(=O)[O-])c4)cc3C)cc2)cc1",
        "note": "Bradford assay dye shifting from 465 nm to 595 nm upon protein binding",
    },
    "mtt": {
        "name": "MTT Tetrazolium Salt",
        "category": "small_molecule",
        "role": "Viability Redox Dye (570 nm)",
        "smiles": "Cc1c(C)sc(-[n+]2nc(-c3ccccc3)nn2-c2ccccc2)n1",
        "note": "3-(4,5-dimethylthiazol-2-yl)-2,5-diphenyltetrazolium cation reduced to formazan",
    },
    "luciferin": {
        "name": "D-Luciferin",
        "category": "small_molecule",
        "role": "Bioluminescent ATP Substrate",
        "smiles": "O=C(O)[C@@H]1CSC(=N1)c1nc2ccc(O)cc2s1",
        "note": "Active ATP-dependent luminescent reporter in CellTiter-Glo viability assay",
    },
    "luminol": {
        "name": "Luminol (ECL Substrate)",
        "category": "small_molecule",
        "role": "Chemiluminescent HRP Substrate",
        "smiles": "Nc1cccc2c1c(=O)[nH][nH]c2=O",
        "note": "Enhanced chemiluminescence (ECL) substrate for Western blot HRP detection",
    },
    "fluorescein": {
        "name": "Fluorescein",
        "category": "small_molecule",
        "role": "Reference Fluorophore (520 nm)",
        "smiles": "O=C1OC2(c3ccc(O)cc3Oc3cc(O)ccc32)c2ccccc12",
        "note": "Standard fluorescence calibration and serial dilution reference dye",
    },
    "dapi": {
        "name": "DAPI",
        "category": "small_molecule",
        "role": "Nuclear DNA Fluorophore",
        "smiles": "NC(=N)c1ccc(-c2cc3ccc(C(=N)N)cc3[nH]2)cc1",
        "note": "4',6-diamidino-2-phenylindole nuclear stain for high-content cell imaging",
    },
    "sybr_green_i": {
        "name": "SYBR Green I (Published Structure)",
        "category": "small_molecule",
        "role": "dsDNA Intercalating Dye",
        "smiles": "CCCN(CCC)c1cc(=CC2=[N+](C)c3ccccc3S2)c2ccccc2n1-c1ccccc1",
        "note": "Asymmetric cyanine dsDNA-binding qPCR/gel fluorophore (published structure)",
    },
    "picogreen": {
        "name": "PicoGreen (Published Cyanine Core)",
        "category": "small_molecule",
        "role": "Ultrasensitive dsDNA Dye",
        "smiles": "CN(C)CCCN(C)c1cc(=CC2=[N+](C)c3ccccc3S2)c2ccccc2n1-c1ccccc1",
        "note": "Asymmetric cyanine dsDNA quantitation fluorophore (480/520 nm)",
    },
    "p_nitrophenyl_phosphate": {
        "name": "p-Nitrophenyl Phosphate (pNPP)",
        "category": "small_molecule",
        "role": "Chromogenic Enzyme Substrate",
        "smiles": "O=[N+]([O-])c1ccc(OP(=O)(O)O)cc1",
        "note": "Chromogenic phosphatase/hydrolase substrate yielding 405 nm p-nitrophenolate",
    },
    "p_nitroaniline": {
        "name": "p-Nitroaniline (LAL Chromophore)",
        "category": "small_molecule",
        "role": "Chromogenic Endotoxin Reporter",
        "smiles": "Nc1ccc([N+](=O)[O-])cc1",
        "note": "405 nm chromophore released by Limulus amebocyte lysate protease cleavage",
    },
    "staurosporine": {
        "name": "Staurosporine",
        "category": "small_molecule",
        "role": "Reference Kinase Inhibitor",
        "smiles": "CO[C@@H]1[C@H](NC)C[C@H]2O[C@]1(C)n1c3ccccc3c3c4c(c5c6ccccc6n2c5c31)C(=O)NC4",
        "note": "Potent reference small-molecule inhibitor for IC50 and viability dose-response",
    },
    "kanamycin": {
        "name": "Kanamycin A",
        "category": "small_molecule",
        "role": "Antibiotic Growth Inhibitor",
        "smiles": "NC[C@H]1O[C@H](O[C@@H]2[C@@H](N)C[C@@H](N)[C@H](O[C@H]3O[C@H](CO)[C@@H](O)[C@H](N)[C@H]3O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
        "note": "Aminoglycoside reference antibiotic for OD600 bacterial growth inhibition",
    },
    "bromobenzene": {
        "name": "4-Bromoanisole (Aryl Bromide)",
        "category": "small_molecule",
        "role": "Electrophile Substrate",
        "smiles": "COc1ccc(Br)cc1",
        "note": "Representative aryl bromide coupling partner in Suzuki-Miyaura XDL protocol",
    },
    "dioxane": {
        "name": "1,4-Dioxane",
        "category": "small_molecule",
        "role": "Cross-Coupling Solvent",
        "smiles": "C1COCCO1",
        "note": "Ethereal co-solvent for Pd-catalyzed Suzuki-Miyaura reaction",
    },
    "phenylboronic_acid": {
        "name": "Phenylboronic Acid",
        "category": "small_molecule",
        "role": "Nucleophile Coupling Partner",
        "smiles": "OB(O)c1ccccc1",
        "note": "Boronic acid partner for Suzuki-Miyaura C-C cross-coupling",
    },
    "haucl4": {
        "name": "Tetrachloroauric Acid (HAuCl4)",
        "category": "small_molecule",
        "role": "Gold Nanoparticle Precursor",
        "smiles": "Cl[Au-](Cl)(Cl)Cl",
        "note": "Square-planar [AuCl4]- precursor for colloidal AuNP seeded growth",
        "custom_3d": "square_planar_aucl4",
    },
    "pd_dppf_cl2": {
        "name": "Pd(dppf)Cl2 Catalyst",
        "category": "small_molecule",
        "role": "Palladium Cross-Coupling Catalyst",
        "smiles": "Cl[Pd](Cl)(P(c1ccccc1)c1ccccc1)P(c1ccccc1)c1ccccc1",
        "note": "Square-planar Pd(II) diphosphine pre-catalyst (bis-phosphine coordination core)",
        "custom_3d": "square_planar_pd_cat",
    },
    "glucose": {
        "name": "D-Glucose (Media Nutrient)",
        "category": "buffer_salt",
        "role": "Cell Culture Media Component",
        "smiles": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        "note": "Primary energy carbon source in DMEM/RPMI cell culture diluent",
    },
    "tryptophan": {
        "name": "L-Tryptophan (LB Broth Peptone)",
        "category": "buffer_salt",
        "role": "Microbial Growth Media Component",
        "smiles": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",
        "note": "Representative tryptone amino acid nutrient in Luria-Bertani (LB) media",
    },
    "tween20_head": {
        "name": "Sorbitan (PBST Wash Surfactant)",
        "category": "buffer_salt",
        "role": "Non-Ionic Wash Surfactant",
        "smiles": "OC[C@H](O)[C@H]1OC[C@H](O)[C@H]1O",
        "note": "Sorbitan headgroup of Polysorbate-20 (0.05% Tween-20) in PBST wash buffer",
    },
    "peg_8000": {
        "name": "PEG (Polyethylene Glycol Repeat)",
        "category": "buffer_salt",
        "role": "Crowding / Precipitation Polymer",
        "smiles": "OCCOCCOCCO",
        "note": "Tetraethylene glycol oligomer representing PEG-8000 in SPRI/Gibson buffers",
    },
    "datp": {
        "name": "dATP (Deoxynucleotide Triphosphate)",
        "category": "small_molecule",
        "role": "PCR / Assembly Nucleotide",
        "smiles": "Nc1ncnc2c1ncn2[C@H]1C[C@H](O)[C@@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)O1",
        "note": "Representative dNTP building block in qPCR and Gibson mastermixes",
    },
}


# ---------------------------------------------------------------------------
# Macromolecules & biological reagents (2D scientific schematic + 3D model)
# Explicitly tagged schematic_3d=True so they are never misrepresented as SMILES
# ---------------------------------------------------------------------------
MACROMOLECULE_SPECS: dict[str, dict[str, Any]] = {
    "bsa": {
        "name": "Bovine Serum Albumin (BSA)",
        "category": "macromolecule",
        "role": "Protein Standard / Blocking Agent",
        "formula": "Protein (583 aa, 3 homologous domains)",
        "mw": 66430.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "globular_protein",
        "accent": "#0284c7",
        "note": "66.4 kDa alpha-helical serum albumin standard and ELISA surface blocker",
    },
    "protein_analyte": {
        "name": "Target Protein Sample / Antigen",
        "category": "macromolecule",
        "role": "Protein Analyte",
        "formula": "Polypeptide (~45 kDa fold)",
        "mw": 45000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "globular_protein",
        "accent": "#0d9488",
        "note": "Soluble folded target protein / clarified lysate analyte",
    },
    "igg_antibody": {
        "name": "IgG Monoclonal Antibody",
        "category": "macromolecule",
        "role": "Capture / Primary Antibody",
        "formula": "Immunoglobulin G (2H + 2L chains)",
        "mw": 150000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "igg_antibody",
        "accent": "#4f46e5",
        "note": "150 kDa Y-shaped bivalent IgG with Fab antigen-binding and Fc domains",
    },
    "hrp_enzyme": {
        "name": "HRP-Antibody Conjugate",
        "category": "macromolecule",
        "role": "Detection Enzyme Conjugate",
        "formula": "IgG-Horseradish Peroxidase (Heme b)",
        "mw": 194000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "enzyme_heme",
        "accent": "#d97706",
        "note": "Heme-containing peroxidase conjugated to secondary antibody for TMB/ECL",
    },
    "streptavidin_hrp": {
        "name": "Streptavidin-HRP Complex",
        "category": "macromolecule",
        "role": "Biotin-Binding Enzyme Complex",
        "formula": "Tetrameric Streptavidin + HRP",
        "mw": 97000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "enzyme_heme",
        "accent": "#ea580c",
        "note": "High-affinity biotin-binding tetramer coupled to horseradish peroxidase",
    },
    "cas9_rnp": {
        "name": "SpCas9 Ribonucleoprotein (RNP)",
        "category": "macromolecule",
        "role": "RNA-Guided Endonuclease",
        "formula": "Cas9 (1368 aa) + ~100 nt sgRNA",
        "mw": 192000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "cas9_rnp",
        "accent": "#7c3aed",
        "note": "Bilobed Cas9 endonuclease loaded with single-guide RNA targeting dsDNA",
    },
    "taq_polymerase": {
        "name": "Taq / KOD DNA Polymerase",
        "category": "macromolecule",
        "role": "Thermostable Polymerase",
        "formula": "Thermostable Pol (832 aa, Mg2+)",
        "mw": 94000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "globular_protein",
        "accent": "#0369a1",
        "note": "Thermostable 5'->3' DNA polymerase active at 68-72 C",
    },
    "rt_enzyme": {
        "name": "Reverse Transcriptase (M-MLV)",
        "category": "macromolecule",
        "role": "RNA-Dependent DNA Polymerase",
        "formula": "RT Enzyme (671 aa)",
        "mw": 75000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "globular_protein",
        "accent": "#2563eb",
        "note": "Synthesizes complementary DNA (cDNA) from RNA template at 42-50 C",
    },
    "limulus_enzyme": {
        "name": "LAL Proclotting Enzyme Cascade",
        "category": "macromolecule",
        "role": "Endotoxin-Activated Serine Protease",
        "formula": "Factor C / B / Proclotting Cascade",
        "mw": 123000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "enzyme_heme",
        "accent": "#0f766e",
        "note": "Limulus amebocyte lysate protease cascade triggered by Gram-negative LPS",
    },
    "dsdna": {
        "name": "Double-Stranded DNA (B-DNA)",
        "category": "macromolecule",
        "role": "Nucleic Acid Template / Insert",
        "formula": "dsDNA Duplex (B-form helix)",
        "mw": 65000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "bdna_helix",
        "accent": "#0284c7",
        "note": "Right-handed B-form DNA double helix (10.5 bp/turn, 3.4 A rise/bp)",
    },
    "plasmid_dna": {
        "name": "Supercoiled Plasmid DNA",
        "category": "macromolecule",
        "role": "Circular Vector DNA",
        "formula": "Circular dsDNA (~4.5 kb)",
        "mw": 2925000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "plasmid_ring",
        "accent": "#0ea5e9",
        "note": "Closed circular double-stranded plasmid vector purified via miniprep",
    },
    "mrna": {
        "name": "Single-Stranded RNA Template",
        "category": "macromolecule",
        "role": "RNA Template",
        "formula": "ssRNA (2'-OH ribose backbone)",
        "mw": 34000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "rna_hairpin",
        "accent": "#e11d48",
        "note": "Single-stranded RNA transcript with secondary stem-loop structure",
    },
    "casein_milk": {
        "name": "Non-Fat Milk Casein Micelle",
        "category": "macromolecule",
        "role": "Western Blot Blocking Agent",
        "formula": "alpha/beta/kappa-Casein Complex",
        "mw": 24000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "globular_protein",
        "accent": "#64748b",
        "note": "5% w/v non-fat dry milk phosphoprotein membrane blocker",
    },
    "endotoxin_lps": {
        "name": "Bacterial Endotoxin (Lipopolysaccharide)",
        "category": "macromolecule",
        "role": "Pyrogen Analyte (LPS)",
        "formula": "Lipid A + Core Oligosaccharide + O-Antigen",
        "mw": 15000.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "lps_amphiphile",
        "accent": "#dc2626",
        "note": "Gram-negative outer membrane lipopolysaccharide detected by LAL assay",
    },
    "mammalian_cell": {
        "name": "Mammalian Cell Suspension",
        "category": "macromolecule",
        "role": "Cellular Assay Sample",
        "formula": "Eukaryotic Cell (~15 um diameter)",
        "mw": 0.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "cell_sphere",
        "accent": "#10b981",
        "note": "Adherent/suspension mammalian cells seeded for imaging or viability assay",
    },
    "spri_bead": {
        "name": "SPRI Carboxyl Paramagnetic Bead",
        "category": "macromolecule",
        "role": "Solid-Phase DNA Purification",
        "formula": "Fe3O4 Core + COOH-Polystyrene Shell",
        "mw": 0.0,
        "smiles": "",
        "schematic_3d": True,
        "motif": "spri_bead",
        "accent": "#b45309",
        "note": "1 um superparamagnetic carboxylate-modified beads for PEG/salt DNA capture",
    },
}


# ---------------------------------------------------------------------------
# Mapping from every reservoir:* name and selReagent liquid class -> molecule IDs
# ---------------------------------------------------------------------------
RESERVOIR_TO_MOLECULES: dict[str, list[tuple[str, str]]] = {
    "reservoir:acid_stop": [("h2so4", "Stop Acid")],
    "reservoir:analyte_sample": [("protein_analyte", "Target Analyte")],
    "reservoir:antigen_sample": [("protein_analyte", "Antigen Sample")],
    "reservoir:aq_nh4cl_quench": [("nh4cl", "Aqueous Quench"), ("water", "Solvent")],
    "reservoir:aryl_bromide_dioxane": [("bromobenzene", "Aryl Bromide"), ("dioxane", "Solvent")],
    "reservoir:ascorbic_acid_seed": [("ascorbic_acid", "Reductant")],
    "reservoir:assay_buffer": [("tris", "Assay Buffer")],
    "reservoir:assay_substrate": [("p_nitrophenyl_phosphate", "Substrate")],
    "reservoir:bca_reagent": [("bca", "BCA Chelator")],
    "reservoir:binding_buffer": [("guanidine_hcl", "Chaotropic Binding Salt")],
    "reservoir:blocking_bsa": [("bsa", "Blocking Protein")],
    "reservoir:blocking_milk": [("casein_milk", "Milk Blocker")],
    "reservoir:boronic_acid_k2co3": [("phenylboronic_acid", "Boronic Acid"), ("k2co3", "Base")],
    "reservoir:bradford_coomassie": [("coomassie_g250", "Bradford Dye")],
    "reservoir:bsa_standard": [("bsa", "Protein Standard")],
    "reservoir:buffer": [("pbs_h2po4", "Buffer")],
    "reservoir:capture_coat": [("igg_antibody", "Capture Antibody")],
    "reservoir:cas9_rnp": [("cas9_rnp", "Cas9-sgRNA RNP")],
    "reservoir:cdna_template": [("dsdna", "cDNA Template")],
    "reservoir:cell_seed": [("mammalian_cell", "Cell Seed")],
    "reservoir:celltiter_viability": [("luciferin", "Luminescent Substrate")],
    "reservoir:cho_supernatant": [("igg_antibody", "Secreted mAb")],
    "reservoir:chromogen_substrate": [("p_nitroaniline", "Chromogenic Substrate")],
    "reservoir:citrate_pH3_6_elute": [("citrate", "pH 3.6 Elution Buffer")],
    "reservoir:clarified_lysate": [("protein_analyte", "His6-Tagged Lysate")],
    "reservoir:coating_antigen": [("protein_analyte", "Coating Antigen")],
    "reservoir:compound_stock": [("staurosporine", "Test Compound"), ("dmso", "DMSO Stock")],
    "reservoir:dna_insert": [("dsdna", "DNA Insert")],
    "reservoir:dna_sample": [("dsdna", "DNA Sample")],
    "reservoir:dna_standard": [("dsdna", "DNA Standard")],
    "reservoir:dna_template": [("dsdna", "DNA Template")],
    "reservoir:drug_compound": [("staurosporine", "Drug Compound"), ("dmso", "DMSO Carrier")],
    "reservoir:drug_inhibitor": [("kanamycin", "Growth Inhibitor")],
    "reservoir:dye": [("fluorescein", "Fluorescent Dye")],
    "reservoir:ecl_substrate": [("luminol", "ECL Chemiluminescent Substrate")],
    "reservoir:elute_250mM_imid": [("imidazole", "250 mM Imidazole Eluent")],
    "reservoir:elution_buffer": [("tris", "Elution Buffer (TE)"), ("edta", "Chelator")],
    "reservoir:endotoxin_sample": [("endotoxin_lps", "LPS Endotoxin")],
    "reservoir:enzyme_catalyst": [("taq_polymerase", "Enzyme Catalyst")],
    "reservoir:enzyme_stock": [("hrp_enzyme", "Enzyme Stock")],
    "reservoir:equil_20mM_imid": [("imidazole", "20 mM Imidazole Equil.")],
    "reservoir:fluor_stain": [("dapi", "Nuclear Fluorophore")],
    "reservoir:gibson_mastermix": [("taq_polymerase", "Assembly Enzymes"), ("datp", "dNTPs"), ("peg_8000", "PEG-8000")],
    "reservoir:h2so4_stop": [("h2so4", "H2SO4 Stop")],
    "reservoir:haucl4_precursor": [("haucl4", "Au(III) Precursor")],
    "reservoir:hrp_conjugate": [("hrp_enzyme", "HRP Conjugate")],
    "reservoir:hrp_secondary": [("hrp_enzyme", "Secondary IgG-HRP")],
    "reservoir:lb_media": [("tryptophan", "LB Broth Media")],
    "reservoir:limulus_enzyme": [("limulus_enzyme", "LAL Enzyme")],
    "reservoir:media_diluent": [("glucose", "Culture Media Diluent")],
    "reservoir:mtt_reagent": [("mtt", "MTT Reagent")],
    "reservoir:nuclease_free_water": [("water", "Nuclease-Free Water")],
    "reservoir:pbs_buffer": [("pbs_h2po4", "PBS Buffer")],
    "reservoir:pbs_diluent": [("pbs_h2po4", "PBS Diluent")],
    "reservoir:pbs_pH7_4": [("pbs_h2po4", "PBS pH 7.4")],
    "reservoir:pd_dppf_cl2_cat": [("pd_dppf_cl2", "Pd(dppf)Cl2 Catalyst")],
    "reservoir:picogreen_dye": [("picogreen", "PicoGreen Dye")],
    "reservoir:plasmid_lysate": [("plasmid_dna", "Plasmid Lysate")],
    "reservoir:primary_ab1": [("igg_antibody", "Primary Antibody")],
    "reservoir:protein_sample": [("protein_analyte", "Protein Sample")],
    "reservoir:qpcr_sybr_mastermix": [("sybr_green_i", "SYBR Green I"), ("taq_polymerase", "Hot-Start Taq"), ("datp", "dNTPs")],
    "reservoir:quench_acid": [("hcl", "Acid Quench")],
    "reservoir:rna_template": [("mrna", "RNA Template")],
    "reservoir:rt_enzyme": [("rt_enzyme", "Reverse Transcriptase")],
    "reservoir:secondary_hrp": [("hrp_enzyme", "Secondary IgG-HRP")],
    "reservoir:spri_beads": [("spri_bead", "SPRI Paramagnetic Beads"), ("peg_8000", "PEG-8000 Crowding")],
    "reservoir:stop_acid": [("h2so4", "Stop Acid")],
    "reservoir:streptavidin_hrp": [("streptavidin_hrp", "Streptavidin-HRP")],
    "reservoir:sybr_dye": [("sybr_green_i", "SYBR Green Dye")],
    "reservoir:sybr_probe": [("sybr_green_i", "SYBR qPCR Probe"), ("datp", "dNTPs")],
    "reservoir:te_diluent": [("tris", "Tris (TE Buffer)"), ("edta", "EDTA Chelator")],
    "reservoir:tmb_substrate": [("tmb", "TMB Substrate")],
    "reservoir:tris_1M_pH8_5_quench": [("tris", "1 M Tris pH 8.5 Neutralizer")],
    "reservoir:trisodium_citrate": [("citrate", "Trisodium Citrate Cap")],
    "reservoir:wash_30mM_imid": [("imidazole", "30 mM Imidazole Wash")],
    "reservoir:wash_buffer": [("pbs_h2po4", "PBS Wash"), ("tween20_head", "0.05% Tween-20")],
    "Microduck_Backpack_Vial1": [("p_nitrophenyl_phosphate", "Vial 1 Substrate")],
}

LIQUID_CLASS_TO_MOLECULES: dict[str, list[tuple[str, str]]] = {
    "aqueous_pbs": [("pbs_h2po4", "Aqueous PBS Buffer"), ("water", "Aqueous Solvent")],
    "glycerol_50_mastermix": [("glycerol", "50% Glycerol Matrix"), ("water", "Aqueous Solvent")],
    "ethanol_80_wash": [("ethanol", "80% Ethanol Wash"), ("water", "Aqueous Co-Solvent")],
    "dmso_100_stock": [("dmso", "100% DMSO Stock")],
    "thermolabile_cas9_igg": [("cas9_rnp", "Thermolabile Cas9"), ("igg_antibody", "Thermolabile IgG")],
    "thermostable_taq_kod": [("taq_polymerase", "Thermostable Taq/KOD"), ("datp", "dNTPs")],
}

GENERIC_PROTOCOL_MOLECULES: dict[str, list[tuple[str, str]]] = {
    "opentrons/dilution_series": [("pbs_h2po4", "A1: PBS Diluent"), ("fluorescein", "A2: Assay Dye")],
    "opentrons/plate_fill": [("pbs_h2po4", "A1: Buffer"), ("fluorescein", "A2: Chromophore"), ("water", "A3: Blank")],
    "opentrons/reservoir_mix": [("pbs_h2po4", "A1: Buffer"), ("fluorescein", "A2: Dye Stock")],
    "rehearsal/broken_aspirate_empty": [("pbs_h2po4", "res:3 Buffer")],
    "rehearsal/broken_mix_contamination": [("pbs_h2po4", "res:1 Buffer"), ("fluorescein", "res:2 Sample Dye")],
    "rehearsal/broken_out_of_range": [("pbs_h2po4", "res:1 Buffer")],
    "rehearsal/broken_overfill": [("pbs_h2po4", "res:1 Buffer")],
    "rehearsal/broken_tip_reuse": [("pbs_h2po4", "res:1 Buffer"), ("fluorescein", "res:2 Sample Dye")],
    "rehearsal/good_serial_dilution": [("pbs_h2po4", "res:1 Diluent"), ("fluorescein", "res:2 Serial Dye")],
    "opentrons/ot_v6_simple": [("pbs_h2po4", "Calibration Buffer"), ("fluorescein", "Trace Dye")],
    "opentrons/ot_v6_heater_shaker": [("guanidine_hcl", "Lysis/Binding Buffer"), ("dsdna", "Nucleic Acid")],
    "opentrons/ot_v6_temp_mag_modules": [("spri_bead", "MagBead Capture"), ("ethanol", "80% Ethanol Wash")],
    "opentrons/ot_v7_simple": [("taq_polymerase", "Mastermix Enzyme"), ("datp", "dNTPs"), ("glycerol", "Enzyme Storage")],
    "opentrons/ot_v8_simple": [("pbs_h2po4", "LLD Calibration Buffer"), ("water", "Reference Water")],
    "opentrons/ot_v8_flex": [("pbs_h2po4", "Assay Buffer"), ("bsa", "Protein Sample")],
    "campaign/ot2_00222e_drug_dosing": [("staurosporine", "Drug Library Stock"), ("dmso", "DMSO Solvent")],
    "campaign/ot2_002af3_qpcr_96_to_384": [("sybr_green_i", "qPCR SYBR Mastermix"), ("taq_polymerase", "Taq Polymerase"), ("datp", "dNTPs")],
    "campaign/ot2_0045f1_slide_dispensing": [("pbs_h2po4", "Array Buffer"), ("fluorescein", "Array Fluorophore")],
    "campaign/wlp_protocol_103": [("guanidine_hcl", "Lysis/Binding"), ("dsdna", "Extracted DNA"), ("ethanol", "Ethanol Wash")],
    "campaign/wlp_protocol_106": [("pbs_h2po4", "PBS Wash"), ("tween20_head", "Tween-20 Surfactant")],
    "campaign/wlp_protocol_122": [("tris", "Lysis Buffer"), ("protein_analyte", "Lysate Enzyme")],
    "campaign/wlp_protocol_132": [("fluorescein", "Fluorometric Reagent"), ("pbs_h2po4", "Assay Buffer")],
    "campaign/bp_1007_centrifuge_clarify": [("protein_analyte", "Clarified Protein"), ("pbs_h2po4", "Clarification Buffer")],
    "campaign/bp_10051_controlled_incubation": [("tryptophan", "LB Growth Media"), ("glucose", "Carbon Source")],
    "campaign/bp_10157_serial_aliquoting": [("pbs_h2po4", "Aliquot Buffer"), ("fluorescein", "Stock Solute")],
    "campaign/bp_10176_endpoint_spectroscopy": [("p_nitrophenyl_phosphate", "Spectroscopy Substrate"), ("pbs_h2po4", "Read Buffer")],
}


def _minify_svg(svg: str) -> str:
    """Strip XML prolog/comments and round floating-point coordinates to 1 decimal."""
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.DOTALL)
    svg = re.sub(r"(\d+\.\d{2,})", lambda m: f"{float(m.group(1)):.1f}", svg)
    svg = re.sub(r"\s+", " ", svg).strip()
    return svg


def _render_rdkit_2d_svg(mol: Chem.Mol, width: int = 220, height: int = 160) -> str:
    """Render a crisp light-background 2D skeletal SVG using RDKit MolDraw2DSVG."""
    mol2d = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(mol2d)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.bondLineWidth = 1.6
    opts.padding = 0.08
    opts.minFontSize = 10
    opts.maxFontSize = 14
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol2d)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    svg = svg.replace(
        f"width='{width}px' height='{height}px'",
        f"viewBox='0 0 {width} {height}' width='100%' height='100%'",
    )
    svg = svg.replace(
        f'width="{width}px" height="{height}px"',
        f'viewBox="0 0 {width} {height}" width="100%" height="100%"',
    )
    return _minify_svg(svg)


def _center_structure(struct: dict[str, Any]) -> dict[str, Any]:
    """Center coordinates at origin and round to 2 decimal places."""
    atoms = struct["atoms"]
    if not atoms:
        return struct
    n = len(atoms)
    mx = sum(a[1] for a in atoms) / n
    my = sum(a[2] for a in atoms) / n
    mz = sum(a[3] for a in atoms) / n
    centered = [
        [a[0], round(a[1] - mx, 2), round(a[2] - my, 2), round(a[3] - mz, 2)]
        for a in atoms
    ]
    return {"atoms": centered, "bonds": struct["bonds"]}


def _custom_3d_geometry(kind: str) -> dict[str, Any]:
    """Exact idealized 3D coordinates for square-planar metal complexes."""
    if kind == "square_planar_aucl4":
        d = 2.28
        atoms = [
            ["Au", 0.0, 0.0, 0.0],
            ["Cl", d, 0.0, 0.0],
            ["Cl", -d, 0.0, 0.0],
            ["Cl", 0.0, d, 0.0],
            ["Cl", 0.0, -d, 0.0],
        ]
        bonds = [[0, 1, 1], [0, 2, 1], [0, 3, 1], [0, 4, 1]]
        return {"atoms": atoms, "bonds": bonds}

    if kind == "square_planar_pd_cat":
        atoms: list[list[Any]] = [
            ["Pd", 0.0, 0.0, 0.0],
            ["Cl", -1.65, -1.65, 0.0],
            ["Cl", 1.65, -1.65, 0.0],
            ["P", -1.62, 1.62, 0.0],
            ["P", 1.62, 1.62, 0.0],
            ["Fe", 0.0, 4.10, 0.0],
        ]
        bonds: list[list[int]] = [
            [0, 1, 1], [0, 2, 1], [0, 3, 1], [0, 4, 1],
        ]
        for side, p_idx in ((-1.0, 3), (1.0, 4)):
            cx, cy = side * 1.65, 3.65
            ring_start = len(atoms)
            for k in range(5):
                ang = 2.0 * math.pi * k / 5.0
                rx = cx + side * 0.15 * math.cos(ang)
                ry = cy + 1.18 * math.cos(ang)
                rz = 1.18 * math.sin(ang)
                atoms.append(["C", round(rx, 2), round(ry, 2), round(rz, 2)])
            for k in range(5):
                bonds.append([ring_start + k, ring_start + ((k + 1) % 5), 4])
            bonds.append([p_idx, ring_start, 1])
            bonds.append([5, ring_start, 1])
            for z_dir in (-1.0, 1.0):
                ph_start = len(atoms)
                px0, py0, pz0 = side * 2.95, 1.25, z_dir * 1.25
                for k in range(6):
                    ang = 2.0 * math.pi * k / 6.0
                    rx = px0 + side * 1.38 * (0.5 + 0.5 * math.cos(ang))
                    ry = py0 + 1.38 * math.sin(ang) * 0.7
                    rz = pz0 + z_dir * 1.38 * (0.5 + 0.5 * math.cos(ang)) * 0.65
                    atoms.append(["C", round(rx, 2), round(ry, 2), round(rz, 2)])
                for k in range(6):
                    bonds.append([ph_start + k, ph_start + ((k + 1) % 6), 4])
                bonds.append([p_idx, ph_start, 1])
        return _center_structure({"atoms": atoms, "bonds": bonds})

    raise ValueError(f"Unknown custom 3D geometry kind: {kind}")


def _embed_single_fragment_3d(frag: Chem.Mol) -> tuple[list[list[Any]], list[list[int]]]:
    """Generate an optimized 3D conformer for a single RDKit molecular fragment."""
    mol3d = Chem.AddHs(frag)
    n_atoms = mol3d.GetNumAtoms()

    if n_atoms == 1:
        el = mol3d.GetAtomWithIdx(0).GetSymbol()
        return [[el, 0.0, 0.0, 0.0]], []

    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    params.useSmallRingTorsions = True
    cid = AllChem.EmbedMolecule(mol3d, params)
    if cid < 0:
        params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol3d, params)
    if cid < 0:
        rdDepictor.Compute2DCoords(mol3d)
        cid = 0
    else:
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol3d):
                AllChem.MMFFOptimizeMolecule(mol3d, maxIters=250)
            else:
                AllChem.UFFOptimizeMolecule(mol3d, maxIters=250)
        except Exception:
            pass

    if frag.GetNumHeavyAtoms() > 26:
        mol3d = Chem.RemoveHs(mol3d)

    conf = mol3d.GetConformer()
    atoms: list[list[Any]] = []
    for atom in mol3d.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        atoms.append([atom.GetSymbol(), round(p.x, 2), round(p.y, 2), round(p.z, 2)])

    bonds: list[list[int]] = []
    for b in mol3d.GetBonds():
        bt = b.GetBondType()
        if bt == Chem.BondType.DOUBLE:
            order = 2
        elif bt == Chem.BondType.TRIPLE:
            order = 3
        elif bt == Chem.BondType.AROMATIC:
            order = 4
        else:
            order = 1
        bonds.append([b.GetBeginAtomIdx(), b.GetEndAtomIdx(), order])

    return atoms, bonds


def _generate_rdkit_3d(mol: Chem.Mol, custom_3d: str | None = None) -> dict[str, Any]:
    """Generate 3D coordinates, handling multi-fragment salts by spacing ions cleanly."""
    if custom_3d:
        return _custom_3d_geometry(custom_3d)

    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    all_atoms: list[list[Any]] = []
    all_bonds: list[list[int]] = []
    x_offset = 0.0
    for frag in frags:
        f_atoms, f_bonds = _embed_single_fragment_3d(frag)
        if not f_atoms:
            continue
        xs = [a[1] for a in f_atoms]
        min_x, max_x = min(xs), max(xs)
        shift = x_offset - min_x if all_atoms else 0.0
        base_idx = len(all_atoms)
        for a in f_atoms:
            all_atoms.append([a[0], round(a[1] + shift, 2), a[2], a[3]])
        for b in f_bonds:
            all_bonds.append([b[0] + base_idx, b[1] + base_idx, b[2]])
        x_offset = (max_x + shift) + 2.8
    return _center_structure({"atoms": all_atoms, "bonds": all_bonds})


def _macromolecule_2d_svg(motif: str, accent: str) -> str:
    """Return a clean, publication-grade 2D scientific schematic SVG (220x160)."""
    if motif == "bdna_helix":
        paths = []
        pts1, pts2 = [], []
        for i in range(25):
            x = 18 + i * 7.6
            t = i * 0.44
            y1 = 80 + 34 * math.sin(t)
            y2 = 80 - 34 * math.sin(t)
            pts1.append(f"{x:.1f},{y1:.1f}")
            pts2.append(f"{x:.1f},{y2:.1f}")
            if i % 2 == 1 and abs(y1 - y2) > 10:
                col = "#0284c7" if (i % 4 == 1) else "#0d9488"
                paths.append(
                    f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" '
                    f'stroke="{col}" stroke-width="2.2" stroke-linecap="round" opacity="0.7"/>'
                )
        body = (
            "".join(paths)
            + f'<polyline fill="none" stroke="{accent}" stroke-width="3.2" stroke-linecap="round" points="{" ".join(pts1)}"/>'
            + f'<polyline fill="none" stroke="#1e293b" stroke-width="3.2" stroke-linecap="round" points="{" ".join(pts2)}"/>'
            + '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">5\'-B-DNA Duplex-3\' (10.5 bp/turn)</text>'
        )
    elif motif == "plasmid_ring":
        body = (
            f'<circle cx="110" cy="76" r="46" fill="none" stroke="{accent}" stroke-width="4"/>'
            '<circle cx="110" cy="76" r="40" fill="none" stroke="#334155" stroke-width="2" stroke-dasharray="5 3"/>'
            '<path d="M110 30 A46 46 0 0 1 153 60" fill="none" stroke="#10b981" stroke-width="6" stroke-linecap="round"/>'
            '<path d="M148 102 A46 46 0 0 1 76 106" fill="none" stroke="#f59e0b" stroke-width="6" stroke-linecap="round"/>'
            '<text x="110" y="73" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" font-weight="600" fill="#0f172a">Plasmid</text>'
            '<text x="110" y="87" text-anchor="middle" font-family="Inter,sans-serif" font-size="9.5" fill="#64748b">ori · AmpR · MCS</text>'
            '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">Supercoiled Circular dsDNA</text>'
        )
    elif motif == "rna_hairpin":
        body = (
            f'<path d="M40 120 L86 120 L86 64 C86 30 134 30 134 64 L134 120 L180 120" fill="none" stroke="{accent}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'
            + "".join(
                f'<line x1="88" y1="{y}" x2="132" y2="{y}" stroke="#64748b" stroke-width="2" stroke-dasharray="3 2"/>'
                for y in (72, 84, 96, 108)
            )
            + '<text x="34" y="124" font-family="Inter,sans-serif" font-size="10" font-weight="600" fill="#334155">5\'</text>'
            + '<text x="184" y="124" font-family="Inter,sans-serif" font-size="10" font-weight="600" fill="#334155">3\'</text>'
            + '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">ssRNA Stem-Loop Secondary Structure</text>'
        )
    elif motif == "igg_antibody":
        body = (
            f'<path d="M104 128 L104 78 L66 36" fill="none" stroke="{accent}" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<path d="M116 128 L116 78 L154 36" fill="none" stroke="{accent}" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>'
            '<path d="M84 74 L56 44" fill="none" stroke="#0ea5e9" stroke-width="5.5" stroke-linecap="round"/>'
            '<path d="M136 74 L164 44" fill="none" stroke="#0ea5e9" stroke-width="5.5" stroke-linecap="round"/>'
            '<line x1="104" y1="86" x2="116" y2="86" stroke="#f59e0b" stroke-width="2.5"/>'
            '<line x1="104" y1="94" x2="116" y2="94" stroke="#f59e0b" stroke-width="2.5"/>'
            '<text x="48" y="34" font-family="Inter,sans-serif" font-size="9.5" font-weight="600" fill="#334155">Fab</text>'
            '<text x="158" y="34" font-family="Inter,sans-serif" font-size="9.5" font-weight="600" fill="#334155">Fab</text>'
            '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">IgG (2H + 2L, -S-S- Hinge · Fc)</text>'
        )
    elif motif == "cas9_rnp":
        body = (
            f'<ellipse cx="88" cy="76" rx="46" ry="38" fill="{accent}" fill-opacity="0.14" stroke="{accent}" stroke-width="2.4"/>'
            '<ellipse cx="132" cy="80" rx="42" ry="34" fill="#0ea5e9" fill-opacity="0.14" stroke="#0ea5e9" stroke-width="2.4"/>'
            '<path d="M56 76 C78 60 112 60 144 76 C158 84 166 64 152 54" fill="none" stroke="#e11d48" stroke-width="3" stroke-linecap="round"/>'
            '<line x1="48" y1="86" x2="168" y2="86" stroke="#0f172a" stroke-width="2.6" stroke-dasharray="6 3"/>'
            '<text x="74" y="64" font-family="Inter,sans-serif" font-size="9.5" font-weight="600" fill="#4c1d95">REC</text>'
            '<text x="132" y="102" font-family="Inter,sans-serif" font-size="9.5" font-weight="600" fill="#0369a1">NUC</text>'
            '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">Bilobed Cas9 + sgRNA-DNA Target</text>'
        )
    elif motif == "enzyme_heme":
        body = (
            f'<path d="M52 84 C44 48 80 28 114 34 C150 40 174 66 164 96 C154 126 112 132 80 120 C60 112 56 102 52 84 Z" fill="{accent}" fill-opacity="0.13" stroke="{accent}" stroke-width="2.5"/>'
            '<polygon points="110,60 126,76 110,92 94,76" fill="#fef3c7" stroke="#d97706" stroke-width="2.2"/>'
            '<circle cx="110" cy="76" r="5" fill="#dc2626"/>'
            '<text x="110" y="112" text-anchor="middle" font-family="Inter,sans-serif" font-size="9.5" font-weight="600" fill="#92400e">Active Site</text>'
            '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">Catalytic Enzyme Fold + Cofactor</text>'
        )
    elif motif == "spri_bead":
        rays = []
        for k in range(12):
            ang = 2.0 * math.pi * k / 12.0
            x1, y1 = 110 + 36 * math.cos(ang), 76 + 36 * math.sin(ang)
            x2, y2 = 110 + 48 * math.cos(ang), 76 + 48 * math.sin(ang)
            rays.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#0284c7" stroke-width="2"/>')
            rays.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="3.2" fill="#dc2626"/>')
        body = (
            "".join(rays)
            + f'<circle cx="110" cy="76" r="36" fill="{accent}" fill-opacity="0.18" stroke="{accent}" stroke-width="2.5"/>'
            + '<circle cx="110" cy="76" r="22" fill="#475569" fill-opacity="0.28" stroke="#334155" stroke-width="2"/>'
            + '<text x="110" y="80" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" font-weight="600" fill="#0f172a">Fe3O4</text>'
            + '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">COOH-Functionalized Paramagnetic Bead</text>'
        )
    elif motif == "cell_sphere":
        body = (
            f'<circle cx="110" cy="76" r="46" fill="{accent}" fill-opacity="0.12" stroke="{accent}" stroke-width="2.6"/>'
            '<circle cx="110" cy="76" r="40" fill="none" stroke="#10b981" stroke-width="1.2" stroke-dasharray="4 3"/>'
            '<ellipse cx="106" cy="74" rx="18" ry="15" fill="#6366f1" fill-opacity="0.22" stroke="#4f46e5" stroke-width="2"/>'
            '<circle cx="102" cy="72" r="5" fill="#4338ca"/>'
            '<ellipse cx="136" cy="64" rx="7" ry="4" fill="#f59e0b" fill-opacity="0.5" stroke="#d97706" stroke-width="1.3"/>'
            '<ellipse cx="82" cy="96" rx="7" ry="4" fill="#f59e0b" fill-opacity="0.5" stroke="#d97706" stroke-width="1.3"/>'
            '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">Eukaryotic Cell (Bilayer + Nucleus)</text>'
        )
    elif motif == "lps_amphiphile":
        body = (
            '<rect x="34" y="54" width="44" height="40" rx="6" fill="#fee2e2" stroke="#dc2626" stroke-width="2"/>'
            '<text x="56" y="78" text-anchor="middle" font-family="Inter,sans-serif" font-size="9.5" font-weight="600" fill="#991b1b">Lipid A</text>'
            '<polygon points="94,74 106,58 124,58 136,74 124,90 106,90" fill="#fef3c7" stroke="#d97706" stroke-width="2"/>'
            '<text x="115" y="78" text-anchor="middle" font-family="Inter,sans-serif" font-size="9" font-weight="600" fill="#92400e">Core</text>'
            '<path d="M78 74 L94 74 M136 74 L152 74" stroke="#334155" stroke-width="2.4"/>'
            '<circle cx="162" cy="74" r="10" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>'
            '<circle cx="182" cy="74" r="10" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>'
            '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">LPS (Lipid A · Core · O-Antigen)</text>'
        )
    else:
        body = (
            f'<path d="M46 96 C54 46 84 44 92 84 C100 122 126 120 134 74 C142 36 168 44 174 88" fill="none" stroke="{accent}" stroke-width="6.5" stroke-linecap="round"/>'
            '<path d="M46 96 C54 46 84 44 92 84 C100 122 126 120 134 74 C142 36 168 44 174 88" fill="none" stroke="#ffffff" stroke-width="1.6" stroke-dasharray="6 5" opacity="0.7"/>'
            '<circle cx="46" cy="96" r="5" fill="#2563eb"/>'
            '<circle cx="174" cy="88" r="5" fill="#dc2626"/>'
            '<text x="36" y="114" font-family="Inter,sans-serif" font-size="9.5" font-weight="600" fill="#1d4ed8">N</text>'
            '<text x="172" y="108" font-family="Inter,sans-serif" font-size="9.5" font-weight="600" fill="#b91c1c">C</text>'
            '<text x="110" y="146" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" fill="#475569">Folded Alpha/Beta Polypeptide Domain</text>'
        )

    return _minify_svg(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 160" width="100%" height="100%">'
        f'<rect width="220" height="160" fill="#ffffff"/>{body}</svg>'
    )


def _macromolecule_3d_structure(motif: str) -> dict[str, Any]:
    """Generate physically accurate coarse-grained 3D coordinates for macromolecule motifs."""
    atoms: list[list[Any]] = []
    bonds: list[list[int]] = []

    if motif == "bdna_helix":
        n_bp = 14
        r = 4.6
        for i in range(n_bp):
            ang = math.radians(i * 34.3)
            y = (i - (n_bp - 1) / 2.0) * 1.45
            x1, z1 = r * math.cos(ang), r * math.sin(ang)
            bx1, bz1 = (r * 0.42) * math.cos(ang), (r * 0.42) * math.sin(ang)
            ang2 = ang + math.radians(145.0)
            x2, z2 = r * math.cos(ang2), r * math.sin(ang2)
            bx2, bz2 = (r * 0.42) * math.cos(ang2), (r * 0.42) * math.sin(ang2)
            idx = len(atoms)
            atoms.append(["P", round(x1, 2), round(y, 2), round(z1, 2)])
            atoms.append(["N", round(bx1, 2), round(y, 2), round(bz1, 2)])
            atoms.append(["O", round(bx2, 2), round(y, 2), round(bz2, 2)])
            atoms.append(["P", round(x2, 2), round(y, 2), round(z2, 2)])
            bonds.append([idx, idx + 1, 1])
            bonds.append([idx + 1, idx + 2, 4])
            bonds.append([idx + 2, idx + 3, 1])
            if i > 0:
                bonds.append([idx - 4, idx, 1])
                bonds.append([idx - 1, idx + 3, 1])
    elif motif == "plasmid_ring":
        n = 30
        R = 6.2
        for i in range(n):
            t = 2.0 * math.pi * i / n
            twist = 6.0 * t
            r_off = 0.85
            for ph, el in ((0.0, "P"), (math.pi, "N")):
                rr = R + r_off * math.cos(twist + ph)
                x = rr * math.cos(t)
                y = rr * math.sin(t)
                z = r_off * math.sin(twist + ph) + 1.4 * math.sin(2.0 * t)
                atoms.append([el, round(x, 2), round(y, 2), round(z, 2)])
            base = 2 * i
            bonds.append([base, base + 1, 1])
            if i > 0:
                bonds.append([base - 2, base, 1])
                bonds.append([base - 1, base + 1, 1])
        bonds.append([2 * (n - 1), 0, 1])
        bonds.append([2 * (n - 1) + 1, 1, 1])
    elif motif == "rna_hairpin":
        n_stem = 8
        for i in range(n_stem):
            ang = math.radians(i * 32.0)
            y = -5.5 + i * 1.15
            atoms.append(["P", round(2.4 * math.cos(ang), 2), round(y, 2), round(2.4 * math.sin(ang), 2)])
            atoms.append(["O", round(-2.4 * math.cos(ang), 2), round(y, 2), round(-2.4 * math.sin(ang), 2)])
            idx = 2 * i
            bonds.append([idx, idx + 1, 4])
            if i > 0:
                bonds.append([idx - 2, idx, 1])
                bonds.append([idx - 1, idx + 1, 1])
        loop_n = 7
        loop_start = len(atoms)
        for k in range(loop_n):
            t = math.pi * (k + 1) / (loop_n + 1)
            x = 2.6 * math.cos(t)
            y = 3.8 + 2.4 * math.sin(t)
            z = 0.8 * math.sin(2 * t)
            atoms.append(["N", round(x, 2), round(y, 2), round(z, 2)])
            if k > 0:
                bonds.append([loop_start + k - 1, loop_start + k, 1])
        bonds.append([2 * (n_stem - 1), loop_start, 1])
        bonds.append([loop_start + loop_n - 1, 2 * (n_stem - 1) + 1, 1])
    elif motif == "igg_antibody":
        def add_chain(pts: list[tuple[float, float, float]], el: str) -> list[int]:
            idxs = []
            for x, y, z in pts:
                idxs.append(len(atoms))
                atoms.append([el, round(x, 2), round(y, 2), round(z, 2)])
                if len(idxs) > 1:
                    bonds.append([idxs[-2], idxs[-1], 1])
            return idxs

        h1 = add_chain([(-0.9, -6.0, 0.3), (-0.9, -4.0, -0.3), (-0.9, -2.0, 0.3), (-0.8, 0.0, 0.0), (-2.3, 1.8, 0.4), (-3.8, 3.6, -0.3), (-5.2, 5.2, 0.3)], "N")
        h2 = add_chain([(0.9, -6.0, -0.3), (0.9, -4.0, 0.3), (0.9, -2.0, -0.3), (0.8, 0.0, 0.0), (2.3, 1.8, -0.4), (3.8, 3.6, 0.3), (5.2, 5.2, -0.3)], "N")
        l1 = add_chain([(-3.5, 1.0, -0.6), (-4.9, 2.7, 0.3), (-6.3, 4.3, -0.3)], "C")
        l2 = add_chain([(3.5, 1.0, 0.6), (4.9, 2.7, -0.3), (6.3, 4.3, 0.3)], "C")
        s1 = len(atoms)
        atoms.append(["S", 0.0, -0.5, 0.15])
        s2 = len(atoms)
        atoms.append(["S", 0.0, -1.6, -0.15])
        bonds.extend([[h1[3], s1, 1], [s1, h2[3], 1], [h1[2], s2, 1], [s2, h2[2], 1]])
        bonds.extend([[h1[4], l1[0], 1], [h1[5], l1[1], 1], [h2[4], l2[0], 1], [h2[5], l2[1], 1]])
    elif motif == "cas9_rnp":
        for cx, el in ((-3.4, "N"), (3.4, "C")):
            start = len(atoms)
            for i in range(14):
                t = i * 0.72
                x = cx + 2.0 * math.cos(t)
                y = -3.8 + i * 0.58
                z = 2.0 * math.sin(t)
                atoms.append([el, round(x, 2), round(y, 2), round(z, 2)])
                if i > 0:
                    bonds.append([start + i - 1, start + i, 1])
        r_start = len(atoms)
        for i in range(10):
            x = -3.6 + i * 0.8
            y = 1.2 * math.sin(i * 0.7)
            z = 1.2 * math.cos(i * 0.7)
            atoms.append(["P", round(x, 2), round(y, 2), round(z, 2)])
            if i > 0:
                bonds.append([r_start + i - 1, r_start + i, 1])
    elif motif == "enzyme_heme":
        atoms.append(["Fe", 0.0, 0.0, 0.0])
        for k in range(4):
            ang = k * math.pi / 2.0
            atoms.append(["N", round(1.8 * math.cos(ang), 2), round(1.8 * math.sin(ang), 2), 0.0])
            bonds.append([0, k + 1, 1])
        bonds.extend([[1, 2, 4], [2, 3, 4], [3, 4, 4], [4, 1, 4]])
        for h_idx in range(3):
            ang0 = h_idx * 2.0 * math.pi / 3.0
            cx, cz = 4.2 * math.cos(ang0), 4.2 * math.sin(ang0)
            start = len(atoms)
            for i in range(9):
                t = i * 1.1
                x = cx + 0.95 * math.cos(t)
                y = -3.6 + i * 0.9
                z = cz + 0.95 * math.sin(t)
                atoms.append(["C", round(x, 2), round(y, 2), round(z, 2)])
                if i > 0:
                    bonds.append([start + i - 1, start + i, 1])
    elif motif in ("spri_bead", "cell_sphere"):
        core_el = "Fe" if motif == "spri_bead" else "N"
        shell_el = "O" if motif == "spri_bead" else "C"
        atoms.append([core_el, 0.0, 0.0, 0.0])
        n_pts = 24
        golden = math.pi * (3.0 - math.sqrt(5.0))
        R = 4.4
        for i in range(n_pts):
            y = 1.0 - (i / float(n_pts - 1)) * 2.0
            rad = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden * i
            x = math.cos(theta) * rad * R
            z = math.sin(theta) * rad * R
            idx = len(atoms)
            atoms.append([shell_el, round(x, 2), round(y * R, 2), round(z, 2)])
            if i % 3 == 0:
                bonds.append([0, idx, 1])
        for i in range(1, len(atoms)):
            for j in range(i + 1, len(atoms)):
                dx = atoms[i][1] - atoms[j][1]
                dy = atoms[i][2] - atoms[j][2]
                dz = atoms[i][3] - atoms[j][3]
                if dx * dx + dy * dy + dz * dz < 8.5:
                    bonds.append([i, j, 1])
    elif motif == "lps_amphiphile":
        for chain in range(3):
            start = len(atoms)
            z0 = (chain - 1) * 1.6
            for k in range(6):
                atoms.append(["C", round(-6.5 + k * 1.05, 2), round(0.45 * ((-1) ** k), 2), round(z0, 2)])
                if k > 0:
                    bonds.append([start + k - 1, start + k, 1])
        p_idx = len(atoms)
        atoms.append(["P", -0.2, 0.0, 0.0])
        for c_end in (5, 11, 17):
            bonds.append([c_end, p_idx, 1])
        prev = p_idx
        for k in range(7):
            idx = len(atoms)
            atoms.append(["O" if k % 2 == 0 else "C", round(1.2 + k * 1.1, 2), round(0.9 * math.sin(k), 2), round(0.7 * math.cos(k), 2)])
            bonds.append([prev, idx, 1])
            prev = idx
    else:
        for h in range(4):
            ang0 = h * math.pi / 2.0
            cx, cz = 2.6 * math.cos(ang0), 2.6 * math.sin(ang0)
            start = len(atoms)
            el = "N" if h % 2 == 0 else "C"
            for i in range(9):
                t = i * (2.0 * math.pi / 3.6)
                y = (-3.6 + i * 0.9) * (1 if h % 2 == 0 else -1)
                x = cx + 1.05 * math.cos(t)
                z = cz + 1.05 * math.sin(t)
                atoms.append([el, round(x, 2), round(y, 2), round(z, 2)])
                if i > 0:
                    bonds.append([start + i - 1, start + i, 1])
            if h > 0:
                bonds.append([start - 1, start, 1])

    return _center_structure({"atoms": atoms, "bonds": bonds})


def build_molecule_registry() -> dict[str, Any]:
    """Build the complete deduplicated 2D + 3D molecule registry for the Studio."""
    molecules: dict[str, dict[str, Any]] = {}

    for mol_id, spec in SMALL_MOLECULE_SPECS.items():
        smiles = spec["smiles"]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES for molecule '{mol_id}': {smiles}")
        canon_smiles = Chem.MolToSmiles(mol, canonical=True)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        mw = round(float(Descriptors.MolWt(mol)), 2)
        svg_2d = _render_rdkit_2d_svg(mol)
        struct_3d = _generate_rdkit_3d(mol, custom_3d=spec.get("custom_3d"))

        if not struct_3d["atoms"]:
            raise ValueError(f"Empty 3D structure generated for '{mol_id}'")

        molecules[mol_id] = {
            "id": mol_id,
            "name": spec["name"],
            "category": spec["category"],
            "role": spec["role"],
            "formula": formula,
            "mw": mw,
            "smiles": canon_smiles,
            "schematic_3d": False,
            "note": spec["note"],
            "svg_2d": svg_2d,
            "struct_3d": struct_3d,
        }

    for mol_id, spec in MACROMOLECULE_SPECS.items():
        svg_2d = _macromolecule_2d_svg(spec["motif"], spec["accent"])
        struct_3d = _macromolecule_3d_structure(spec["motif"])
        molecules[mol_id] = {
            "id": mol_id,
            "name": spec["name"],
            "category": "macromolecule",
            "role": spec["role"],
            "formula": spec["formula"],
            "mw": spec["mw"],
            "smiles": "",
            "schematic_3d": True,
            "note": spec["note"],
            "svg_2d": svg_2d,
            "struct_3d": struct_3d,
        }

    def _validate_map(mapping: dict[str, list[tuple[str, str]]], label: str) -> dict[str, list[dict[str, str]]]:
        out: dict[str, list[dict[str, str]]] = {}
        for key, pairs in mapping.items():
            items = []
            for mid, role in pairs:
                if mid not in molecules:
                    raise KeyError(f"{label}['{key}'] references unknown molecule_id '{mid}'")
                items.append({"id": mid, "role": role})
            out[key] = items
        return out

    reservoir_map = _validate_map(RESERVOIR_TO_MOLECULES, "RESERVOIR_TO_MOLECULES")
    liquid_class_map = _validate_map(LIQUID_CLASS_TO_MOLECULES, "LIQUID_CLASS_TO_MOLECULES")
    generic_protocol_map = _validate_map(GENERIC_PROTOCOL_MOLECULES, "GENERIC_PROTOCOL_MOLECULES")

    n_small = sum(1 for m in molecules.values() if m["category"] == "small_molecule")
    n_buf = sum(1 for m in molecules.values() if m["category"] == "buffer_salt")
    n_macro = sum(1 for m in molecules.values() if m["category"] == "macromolecule")

    return {
        "molecules": molecules,
        "reservoir_map": reservoir_map,
        "liquid_class_map": liquid_class_map,
        "generic_protocol_map": generic_protocol_map,
        "stats": {
            "total_unique_molecules": len(molecules),
            "small_molecules_rdkit": n_small,
            "buffers_salts_rdkit": n_buf,
            "macromolecules_schematic": n_macro,
            "mapped_reservoirs": len(reservoir_map),
            "mapped_liquid_classes": len(liquid_class_map),
        },
    }


def resolve_protocol_molecules(
    protocol: dict[str, Any],
    registry: dict[str, Any],
) -> list[dict[str, str]]:
    """Resolve all unique molecules for a given Studio protocol dict."""
    seen: set[str] = set()
    resolved: list[dict[str, str]] = []
    res_map = registry["reservoir_map"]
    gen_map = registry["generic_protocol_map"]
    liq_map = registry["liquid_class_map"]

    def _add(mol_id: str, role: str, source: str) -> None:
        if mol_id not in seen:
            seen.add(mol_id)
            resolved.append({"id": mol_id, "role": role, "source": source})

    for step in protocol.get("raw_steps", []) or []:
        if not isinstance(step, dict):
            continue
        src = str(step.get("source", "") or "")
        if src in res_map:
            for item in res_map[src]:
                _add(item["id"], item["role"], src)

    pid = str(protocol.get("protocol_id", ""))
    if pid in gen_map:
        for item in gen_map[pid]:
            _add(item["id"], item["role"], "protocol_stock")

    reagent_id = str(protocol.get("default_reagent_id", "aqueous_pbs") or "aqueous_pbs")
    if not resolved and reagent_id in liq_map:
        for item in liq_map[reagent_id]:
            _add(item["id"], item["role"], reagent_id)

    return resolved
