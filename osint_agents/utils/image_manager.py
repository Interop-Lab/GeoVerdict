"""Reference image URL shortening and Markdown cleanup helpers."""

import re
import os
from typing import Dict
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)

class ReferenceImageManager:
    """Singleton manager for URL-to-short-name mappings."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ReferenceImageManager, cls).__new__(cls)
            cls._instance._init_manager()
        return cls._instance

    def _init_manager(self):
        # URL -> ShortName
        self.url_to_short: Dict[str, str] = {}
        # ShortName -> URL
        self.short_to_url: Dict[str, str] = {}
        # Track base-name counts to avoid collisions.
        self.name_counts: Dict[str, int] = {}

    def shorten_url(self, url: str) -> str:
        """Convert a long image URL into a stable short filename."""
        if not url:
            return ""
        
        # Keep data URIs unchanged; cleanup usually removes them.
        if url.startswith("data:"):
            return url

        if url in self.url_to_short:
            return self.url_to_short[url]

        # Prefix with ref_ to avoid colliding with locally generated tool images.
        basename = os.path.basename(url.split('?')[0])
        if not basename or '.' not in basename:
            basename = "image.jpg"
        
        name_part, ext_part = os.path.splitext(basename)
        
        # Resolve filename collisions.
        if name_part not in self.name_counts:
            short_name = f"ref_{basename}"
            self.name_counts[name_part] = 0
        else:
            self.name_counts[name_part] += 1
            short_name = f"ref_{name_part}_{self.name_counts[name_part]}{ext_part}"

        # Store both directions.
        self.url_to_short[url] = short_name
        self.short_to_url[short_name] = url
        
        return short_name

    def resolve_short_name(self, name_or_url: str) -> str:
        """Resolve a short filename back to its source URL when known."""
        if name_or_url in self.short_to_url:
            return self.short_to_url[name_or_url]
        return name_or_url

    def clean_markdown(self, text: str) -> str:
        """Remove inline base64 images and shorten remote image URLs."""
        if not text:
            return ""

        # Remove inline base64 placeholders.
        text = re.sub(r'!\[.*?\]\(data:image\/[a-z]+;base64,[A-Za-z0-9+/=]+\)', '', text)

        # Replace remote image URLs while leaving non-HTTP targets unchanged.
        def replace_match(match):
            caption = match.group(1)
            url = match.group(2)
            if url.startswith(('http://', 'https://')):
                short_name = self.shorten_url(url)
                return f'![{caption}]({short_name})'
            return match.group(0)

        # Markdown image syntax with an HTTP(S) URL.
        text = re.sub(r'!\[(.*?)\]\((https?://\S+)\)', replace_match, text)
        
        # Collapse blank lines introduced by removal.
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text

# Global singleton.
reference_image_manager = ReferenceImageManager()
