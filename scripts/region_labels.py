"""Coordinate-based region labels for first-pass plant blindspot summaries."""

from __future__ import annotations


def orchidaceae_region_label(lon: float, lat: float) -> str:
    """Label 1-degree candidate cells using the previous Orchidaceae workflow rules."""
    if 95 <= lon <= 108 and 20 <= lat <= 25:
        return "Southwest China / northern Indochina"
    if 102 <= lon <= 111 and 10 <= lat < 20:
        return "Central Vietnam / Indochina"
    if 85 <= lon <= 96 and 25 <= lat <= 31:
        return "Eastern Himalaya"
    if 140 <= lon <= 162 and -11 <= lat <= -6:
        return "New Guinea and Solomon Islands"
    if 108 <= lon <= 125 and -9 <= lat <= 1:
        return "Sundaland / Sulawesi"
    if -82 <= lon <= -70 and -16 <= lat <= 2:
        return "Northern Andes"
    if -80 <= lon <= -74 and 2 < lat <= 8:
        return "Choco-Darien / Colombian Andes"
    if -97 <= lon <= -88 and 14 <= lat <= 18:
        return "Mesoamerica"
    if -84 <= lon <= -80 and 7 <= lat <= 10:
        return "Central America"
    if -78 <= lon <= -74 and 18 <= lat <= 22:
        return "Caribbean"
    if 74 <= lon <= 78 and 8 <= lat <= 13:
        return "Western Ghats"
    if -50 <= lon <= -38 and -24 <= lat <= -15:
        return "Brazilian Atlantic Forest"
    if -52 <= lon <= -48 and -30 <= lat <= -25:
        return "Southern Atlantic Forest"
    if -58 <= lon <= -40 and -15 <= lat < -5:
        return "Brazilian Cerrado / inland Atlantic transition"
    if -58 <= lon <= -50 and -5 <= lat <= 6:
        return "Guiana Shield / Amazonian margin"
    if 23 <= lon <= 33 and -20 <= lat <= -9:
        return "Zambezian region"
    if -64 <= lon <= -60 and 9 <= lat <= 12:
        return "Caribbean island arc"
    return "Other candidate regions"


def global_plant_region_label(lon: float, lat: float) -> str:
    """Broad region labels shared by cross-taxon plant summaries."""
    orchid_label = orchidaceae_region_label(lon, lat)
    if orchid_label != "Other candidate regions":
        return orchid_label
    if -84 <= lon <= -70 and -5 <= lat <= 8:
        return "Northwestern South America"
    if -70 <= lon <= -60 and 15 <= lat <= 20:
        return "Greater Antilles"
    if -100 <= lon <= -92 and 18 < lat <= 21:
        return "Central Mexico"
    if -88 <= lon <= -82 and 10 <= lat <= 14:
        return "Central America"
    if -40 <= lon <= -34 and -12 <= lat <= -6:
        return "Northeastern Brazil"
    if -58 <= lon <= -52 and -32 <= lat <= -26:
        return "Pampas / southern Atlantic transition"
    if 70 <= lon <= 78 and 18 <= lat <= 23:
        return "Western India"
    if 0 <= lon <= 10 and 0 <= lat <= 6:
        return "Gulf of Guinea forests"
    if -66 <= lon <= -58 and 49 <= lat <= 54:
        return "Northeastern North America"
    if 106 <= lon <= 114 and 22 <= lat <= 28:
        return "South China"
    if 113 <= lon <= 121 and -36 <= lat <= -31:
        return "Southwestern Australia"
    if 15 <= lon <= 24 and -36 <= lat <= -32:
        return "Cape Floristic Region"
    return "Other candidate regions"


def label_region(lon: float, lat: float, taxon_label: str = "orchidaceae") -> str:
    if taxon_label.lower() == "orchidaceae":
        return orchidaceae_region_label(lon, lat)
    return global_plant_region_label(lon, lat)
