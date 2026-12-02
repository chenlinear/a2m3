from .paths import DATA_DIR

neutrino_sources = {
    "NGC_1068": {
        "source_name": "NGC_1068",
        "catalog_name_list": ["4FGL-DR2", "MAGIC", "BAT105m", "RASS"],
        "sed_path": f"{DATA_DIR}/sed_ngc1068_968319c5.csv",
        "schwarzschild_radius": 3.9e12,
        "redshift": 0.003355,
        "column_density": 1e25,
        "max_score_on_corner_plot": 1e3
    },
    "TXS_0506p056": {
        "source_name": "TXS_0506p056",
        "catalog_name_list": ["2FHL", "MMDCGR", "MMDCXRT", "MMDCNuX"],
        "sed_path": f"{DATA_DIR}/sed_txs_0506+056_87a2786b.csv",
        "schwarzschild_radius": 9.3e13,
        "redshift": 0.3365,
        "column_density": 1.11e21,
        "max_score_on_corner_plot": 1e4
    },
    "NGC_4151": {
        "source_name": "NGC_4151",
        "catalog_name_list": ["Fermi_LAT", "BAT157m", "4XMM-DR14_without_2nd_4th_and_rightmost", "ART-XC_highest"],
        "sed_path": f"{DATA_DIR}/sed_ngc4151_e6972204.csv",
        "schwarzschild_radius": 5e12,
        "redshift": 0.00368,
        "column_density": 2.3e23,
        "max_score_on_corner_plot": 1e3
    },
    "CGCG_420m015": {
        "source_name": "CGCG_420m015",
        "catalog_name_list": ["Fermi_LAT", "4XMM-DR13_without_lowest_3", "BAT105m"],
        "sed_path": f"{DATA_DIR}/sed_cgcg_420-015_706f967c.csv",
        "schwarzschild_radius": 5.9e13,
        "redshift": 0.0294,
        "column_density": 7.15e23,
        "max_score_on_corner_plot": 5e2
    },
    "Circinus_Galaxy": {
        "source_name": "Circinus_Galaxy",
        "catalog_name_list": ["4FGL-DR3", "4FGL-DR4", "BAT105m", "OUSXB_highest", "OUSXB_leftmost_highest"],
        "sed_path": f"{DATA_DIR}/sed_circinusgalaxy_21c066db.csv",
        "schwarzschild_radius": 5e11,
        "redshift": 0.00096,
        "column_density": 6.10e24,
        "max_score_on_corner_plot": 5e2
    },
    "NGC_7469": {
        "source_name": "NGC_7469",
        "catalog_name_list": ["Fermi_LAT", "BAT105m", "WGACAT"],
        "sed_path": f"{DATA_DIR}/sed_ngc7469_2bdd424a.csv",
        "schwarzschild_radius": 2.66e12,
        "redshift": 0.0162,
        "column_density": 1.63e21,
        "max_score_on_corner_plot": 1e3
    }
}