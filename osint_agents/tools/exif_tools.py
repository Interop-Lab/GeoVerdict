"""EXIF extraction helpers for image metadata, GPS coordinates, timestamps, and camera fields."""

import os
import json
from typing import Dict, Any
from datetime import datetime
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)

try:
    from PIL import Image
    from PIL.ExifTags import TAGS, GPSTAGS
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    logger.warning("PIL/Pillow not available. EXIF extraction will be limited.")

try:
    import exifread
    EXIFREAD_AVAILABLE = True
except ImportError:
    EXIFREAD_AVAILABLE = False
    logger.warning("exifread not available. Will use PIL only.")


def convert_to_degrees(value):
    """Convert to degrees helper."""
    if not value:
        return None
    
    try:
        d, m, s = value
        return float(d) + float(m) / 60.0 + float(s) / 3600.0
    except (ValueError, TypeError, IndexError):
        return None


def get_exif_data_pil(image_path: str) -> Dict[str, Any]:
    """Get exif data pil helper."""
    if not PIL_AVAILABLE:
        return {"error": "PIL/Pillow not available"}
    
    try:
        image = Image.open(image_path)
        exif_data = {}
        
        if hasattr(image, '_getexif') and image._getexif() is not None:
            exif = image._getexif()
            
            for tag_id, value in exif.items():
                tag = TAGS.get(tag_id, tag_id)
                
                if tag == "GPSInfo":
                    gps_data = {}
                    for gps_tag_id, gps_value in value.items():
                        gps_tag = GPSTAGS.get(gps_tag_id, gps_tag_id)
                        gps_data[gps_tag] = gps_value
                    
                    if "GPSLatitude" in gps_data and "GPSLongitude" in gps_data:
                        lat = convert_to_degrees(gps_data["GPSLatitude"])
                        lon = convert_to_degrees(gps_data["GPSLongitude"])
                        
                        if gps_data.get("GPSLatitudeRef") == "S":
                            lat = -lat
                        if gps_data.get("GPSLongitudeRef") == "W":
                            lon = -lon
                        
                        exif_data["GPS"] = {
                            "latitude": lat,
                            "longitude": lon,
                            "latitude_ref": gps_data.get("GPSLatitudeRef"),
                            "longitude_ref": gps_data.get("GPSLongitudeRef"),
                            "altitude": gps_data.get("GPSAltitude"),
                            "altitude_ref": gps_data.get("GPSAltitudeRef"),
                        }
                    else:
                        exif_data["GPS"] = gps_data
                else:
                    if tag == "DateTime" or tag == "DateTimeOriginal" or tag == "DateTimeDigitized":
                        try:
                            dt = datetime.strptime(str(value), "%Y:%m:%d %H:%M:%S")
                            exif_data[tag] = dt.isoformat()
                        except:
                            exif_data[tag] = str(value)
                    else:
                        exif_data[tag] = str(value)
        
        return exif_data
    
    except Exception as e:
        logger.error(f"Error extracting EXIF with PIL: {e}")
        return {"error": str(e)}


def get_exif_data_exifread(image_path: str) -> Dict[str, Any]:
    """Get exif data exifread helper."""
    if not EXIFREAD_AVAILABLE:
        return {"error": "exifread not available"}
    
    try:
        with open(image_path, 'rb') as f:
            tags = exifread.process_file(f, details=True)
        
        exif_data = {}
        gps_data = {}
        
        for tag, value in tags.items():
            if tag.startswith("JPEGThumbnail") or tag.startswith("TIFFThumbnail"):
                continue
            
            if tag.startswith("GPS "):
                gps_key = tag.replace("GPS ", "")
                gps_data[gps_key] = str(value)
            else:
                clean_tag = tag.replace("EXIF ", "").replace("Image ", "")
                exif_data[clean_tag] = str(value)
        
        if "GPS GPSLatitude" in tags and "GPS GPSLongitude" in tags:
            try:
                lat = tags["GPS GPSLatitude"]
                lon = tags["GPS GPSLongitude"]
                lat_ref = tags.get("GPS GPSLatitudeRef", "N")
                lon_ref = tags.get("GPS GPSLongitudeRef", "E")
                
                lat_deg = float(lat.values[0]) + float(lat.values[1]) / 60.0 + float(lat.values[2]) / 3600.0
                lon_deg = float(lon.values[0]) + float(lon.values[1]) / 60.0 + float(lon.values[2]) / 3600.0
                
                if lat_ref.values[0] == "S":
                    lat_deg = -lat_deg
                if lon_ref.values[0] == "W":
                    lon_deg = -lon_deg
                
                exif_data["GPS"] = {
                    "latitude": lat_deg,
                    "longitude": lon_deg,
                    "latitude_ref": str(lat_ref),
                    "longitude_ref": str(lon_ref),
                }
                
                if "GPS GPSAltitude" in tags:
                    exif_data["GPS"]["altitude"] = str(tags["GPS GPSAltitude"])
            except Exception as e:
                logger.warning(f"Error parsing GPS data: {e}")
                exif_data["GPS"] = gps_data
        
        return exif_data
    
    except Exception as e:
        logger.error(f"Error extracting EXIF with exifread: {e}")
        return {"error": str(e)}


def extract_exif_info(image_path: str, use_exifread: bool = True) -> Dict[str, Any]:
    """Extract exif info helper."""
    if not os.path.exists(image_path):
        return {"error": f"Image file does not exist: {image_path}"}
    
    result = {
        "image_path": image_path,
        "has_exif": False,
        "gps_available": False,
    }
    
    if use_exifread and EXIFREAD_AVAILABLE:
        exif_data = get_exif_data_exifread(image_path)
        if "error" not in exif_data:
            result.update(exif_data)
            result["has_exif"] = True
            result["gps_available"] = "GPS" in exif_data and "latitude" in exif_data.get("GPS", {})
    
    if not result.get("has_exif") and PIL_AVAILABLE:
        exif_data = get_exif_data_pil(image_path)
        if "error" not in exif_data:
            result.update(exif_data)
            result["has_exif"] = True
            if "GPS" in exif_data and "latitude" in exif_data.get("GPS", {}):
                result["gps_available"] = True
    
    if not result.get("has_exif"):
        result["error"] = "No EXIF data found or extraction failed"
    
    return result


def extract_exif_info_func(image_path: str) -> str:
    """Extract exif info func helper."""
    try:
        result = extract_exif_info(image_path)
        return json.dumps(result, ensure_ascii=False, indent=2)
    except Exception as e:
        error_result = {
            "error": str(e),
            "image_path": image_path,
            "has_exif": False,
        }
        return json.dumps(error_result, ensure_ascii=False)

