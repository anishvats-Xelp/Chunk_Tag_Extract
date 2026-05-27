"""
Gemini-based processor for pump extraction.
Uses Google Gemini for both embeddings and extraction.
"""

import re
import json
import warnings
import os
from typing import List, Dict, Tuple, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from chunking_strategies import get_chunking_strategy, ChunkingStrategy
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)


class GeminiTenderDocumentProcessor:
    """Process tender documents using Google Gemini for embeddings and extraction."""
    
    def __init__(
        self, 
        api_key: str,
        chunk_size: int = 500, 
        overlap: int = 100,
        chunking_strategy: str = 'markdown',
        embedding_model: str = 'models/gemini-embedding-001',
        generation_model: str = 'models/gemini-2.5-flash',
        semantic_threshold: float = 0.7
    ):
        """
        Initialize the Gemini-based processor.
        
        Args:
            api_key: Google API key for Gemini
            chunk_size: Number of characters per chunk
            overlap: Number of overlapping characters
            chunking_strategy: Strategy to use ('fixed', 'markdown', 'recursive')
            embedding_model: Gemini embedding model name
            generation_model: Gemini generation model name
            semantic_threshold: Similarity threshold for semantic search (0-1)
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunking_strategy_name = chunking_strategy
        self.semantic_threshold = semantic_threshold
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        self.embedding_model = embedding_model
        self.generation_model = generation_model
        
        # Initialize generation model
        self.model = genai.GenerativeModel(generation_model)
        
        # Initialize chunking strategy
        if chunking_strategy == 'markdown':
            self.chunker = get_chunking_strategy(
                'markdown',
                max_chunk_size=chunk_size * 2,
                min_chunk_size=chunk_size // 2
            )
        elif chunking_strategy == 'recursive':
            self.chunker = get_chunking_strategy(
                'recursive',
                chunk_size=chunk_size,
                overlap=overlap
            )
        else:  # fixed
            self.chunker = get_chunking_strategy(
                'fixed',
                chunk_size=chunk_size,
                overlap=overlap
            )
        
        # Keywords for fallback
        self.pump_keywords = [
            'pump', 'pumps', 'pumping', 'centrifugal', 'submersible',
            'flow rate', 'discharge', 'suction', 'impeller', 'motor',
            'head', 'pressure', 'gpm', 'lpm', 'hp', 'kw', 'rpm',
            'volute', 'seal', 'bearing', 'shaft', 'casing'
        ]
    
    def read_markdown(self, file_path: str) -> str:
        """Read markdown file content."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def chunk_document(self, text: str) -> List[Dict]:
        """Split document into chunks using the configured strategy."""
        return self.chunker.chunk(text)
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings from Gemini for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Numpy array of embeddings
        """
        embeddings = []
        
        for i, text in enumerate(texts):
            try:
                # Check text length
                text_length = len(text)
                if text_length > 10000:  # Gemini has limits
                    print(f"Warning: Text {i} is too long ({text_length} chars). Truncating to 10000 chars.")
                    text = text[:10000]
                
                # Gemini embedding API
                result = genai.embed_content(
                    model=self.embedding_model,
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(result['embedding'])
                
            except Exception as e:
                print(f"ERROR: Failed to get embedding for text {i} (length {len(text)})")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {str(e)}")
                print(f"Text preview: {text[:200]}...")
                print("-" * 80)
                # Fallback: zero vector
                embeddings.append([0.0] * 3072)  # Gemini embedding dimension (updated)
        
        return np.array(embeddings)
    
    def keyword_search(self, chunk: Dict) -> Tuple[bool, int, List[str]]:
        """
        Check if chunk contains pump-related keywords (fallback method).
        
        Args:
            chunk: Chunk dictionary
            
        Returns:
            Tuple of (has_keywords, keyword_count, matched_keywords)
        """
        text_lower = chunk['text'].lower()
        matched_keywords = []
        
        for keyword in self.pump_keywords:
            if keyword in text_lower:
                matched_keywords.append(keyword)
        
        keyword_count = len(matched_keywords)
        has_keywords = keyword_count > 0
        
        return has_keywords, keyword_count, matched_keywords
    
    def semantic_search_with_gemini(
        self, 
        chunks: List[Dict], 
        threshold: float = None
    ) -> List[Dict]:
        """
        Use Gemini embeddings for semantic similarity search.
        
        Args:
            chunks: List of chunk dictionaries
            threshold: Similarity threshold (0-1). If None, uses self.semantic_threshold
            
        Returns:
            List of chunks with similarity scores
        """
        # Use instance threshold if not provided
        if threshold is None:
            threshold = self.semantic_threshold
        
        print(f"Getting embeddings from Gemini for {len(chunks)} chunks...")
        print(f"Using semantic threshold: {threshold}")
        
        # Reference pump-related queries
        pump_queries = [
            "pump specifications and technical details",
            "pump flow rate pressure head motor power",
            "centrifugal submersible pump requirements"
        ]
        
        # Get embeddings for queries
        print("Getting embeddings for reference queries...")
        query_embeddings = self.get_embeddings(pump_queries)
        
        # Check if query embeddings are valid
        query_valid = not np.all(query_embeddings == 0)
        if not query_valid:
            print("ERROR: Failed to get embeddings for reference queries!")
            print("This might be an API key issue or network problem.")
        
        # Get embeddings for chunks
        print(f"Getting embeddings for {len(chunks)} chunks...")
        chunk_texts = [chunk['text'] for chunk in chunks]
        chunk_embeddings = self.get_embeddings(chunk_texts)
        
        # Count how many chunks got valid embeddings
        valid_embeddings = sum(1 for emb in chunk_embeddings if not np.all(emb == 0))
        failed_embeddings = len(chunks) - valid_embeddings
        print(f"Successfully got embeddings for {valid_embeddings}/{len(chunks)} chunks")
        if failed_embeddings > 0:
            print(f"WARNING: Failed to get embeddings for {failed_embeddings} chunks")
        
        # Calculate similarities
        similarities = cosine_similarity(chunk_embeddings, query_embeddings)
        max_similarities = similarities.max(axis=1)
        
        # Add similarity scores to chunks
        for i, chunk in enumerate(chunks):
            chunk['semantic_score'] = float(max_similarities[i])
            chunk['is_pump_related_semantic'] = max_similarities[i] >= threshold
            # Add flag to indicate if embedding failed
            chunk['embedding_failed'] = np.all(chunk_embeddings[i] == 0)
        
        return chunks
    
    def tag_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Tag chunks based on keyword and Gemini semantic search.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            List of tagged chunks
        """
        # Perform keyword search
        for chunk in chunks:
            has_keywords, keyword_count, matched_keywords = self.keyword_search(chunk)
            chunk['has_pump_keywords'] = has_keywords
            chunk['keyword_count'] = keyword_count
            chunk['matched_keywords'] = matched_keywords
        
        # Perform semantic search with Gemini
        chunks = self.semantic_search_with_gemini(chunks)
        
        # OPTION 1: AND logic - Require BOTH methods (more strict)
        for chunk in chunks:
            chunk['is_pump_related'] = (
                chunk['has_pump_keywords'] and 
                chunk['is_pump_related_semantic'] and
                not chunk.get('embedding_failed', False)
            )
        
        # OPTION 2: OR logic with minimum keyword count (balanced)
        # for chunk in chunks:
        #     # Require either: high semantic score OR multiple keywords
        #     chunk['is_pump_related'] = (
        #         chunk['is_pump_related_semantic'] or 
        #         (chunk['has_pump_keywords'] and chunk['keyword_count'] >= 3)
        #     )
        
        # OPTION 3: Weighted score (most sophisticated)
        # for chunk in chunks:
        #     # Normalize keyword count (0-1 scale)
        #     keyword_score = min(chunk['keyword_count'] / 10.0, 1.0)
        #     semantic_score = chunk['semantic_score']
        #     
        #     # Weighted combination (60% semantic, 40% keywords)
        #     combined_score = (semantic_score * 0.6) + (keyword_score * 0.4)
        #     chunk['combined_score'] = combined_score
        #     chunk['is_pump_related'] = combined_score >= 0.5
        
        return chunks
    
    def _group_chunks_by_section(self, chunks: List[Dict]) -> List[List[Dict]]:
        """
        Group CONSECUTIVE chunks that belong to the same section.
        Only groups chunks that are adjacent in the document AND have the same section header.
        Breaks groups when header level changes (e.g., ## to ###) to respect subsections.
        
        Args:
            chunks: List of pump-related chunks (must be sorted by chunk ID)
            
        Returns:
            List of chunk groups (each group is a list of consecutive chunks from same section)
        """
        if not chunks:
            return []
        
        # Sort chunks by ID to ensure they're in document order
        sorted_chunks = sorted(chunks, key=lambda x: x['id'])
        
        groups = []
        current_group = [sorted_chunks[0]]
        
        for i in range(1, len(sorted_chunks)):
            prev_chunk = sorted_chunks[i-1]
            curr_chunk = sorted_chunks[i]
            
            # Check if chunks are CONSECUTIVE (IDs differ by 1)
            is_consecutive = (curr_chunk['id'] - prev_chunk['id']) == 1
            
            # Check if chunks have the same section header AND header level
            same_section = False
            if is_consecutive and prev_chunk.get('header') and curr_chunk.get('header'):
                # Must have same header AND same header level
                same_header = prev_chunk['header'] == curr_chunk['header']
                same_level = prev_chunk.get('header_level') == curr_chunk.get('header_level')
                same_section = same_header and same_level
            
            # Only group if BOTH consecutive AND same section (header + level)
            if is_consecutive and same_section:
                current_group.append(curr_chunk)
            else:
                # Start a new group
                groups.append(current_group)
                current_group = [curr_chunk]
        
        # Add the last group
        if current_group:
            groups.append(current_group)
        
        # Debug: Print grouping information
        print(f"\nChunk Grouping Summary:")
        print(f"  Total pump-related chunks: {len(sorted_chunks)}")
        print(f"  Created {len(groups)} groups:")
        for idx, group in enumerate(groups, 1):
            chunk_ids = [c['id'] for c in group]
            header = group[0].get('header', 'N/A')
            header_level = group[0].get('header_level', 'N/A')
            print(f"    Group {idx}: Chunks {chunk_ids[0]}-{chunk_ids[-1]} ({len(chunk_ids)} chunks) | Header: {header[:60]}... | Level: {header_level}")
        
        return groups
    
    def extract_pump_details_with_gemini(self, chunks: List[Dict]) -> List[Dict]:
        """
        Extract pump specifications using Gemini LLM.
        Groups adjacent chunks from the same section to avoid duplicate extractions.
        
        Args:
            chunks: List of tagged chunks
            
        Returns:
            List of extracted pump details
        """
        pump_related_chunks = [c for c in chunks if c['is_pump_related']]
        pumps = []
        
        print(f"Extracting pump details from {len(pump_related_chunks)} chunks using Gemini...")
        
        # Group chunks by section to avoid duplicate extractions
        chunk_groups = self._group_chunks_by_section(pump_related_chunks)
        print(f"Grouped {len(pump_related_chunks)} chunks into {len(chunk_groups)} sections")
        
        for group in chunk_groups:
            # Combine text from all chunks in the group
            combined_text = "\n\n".join([chunk['text'] for chunk in group])
            chunk_ids = [chunk['id'] for chunk in group]
            
            # Use the first chunk's metadata for reference
            first_chunk = group[0]
            
            # Create prompt for Gemini
            prompt = f"""
You are an expert at extracting pump specifications from technical documents.

Analyze the following text and extract ALL DISTINCT pump specifications you can find.
There may be multiple DIFFERENT pumps mentioned in the text.

IMPORTANT: 
- Only create separate pump entries if they have DIFFERENT specifications
- If the text describes the SAME pump with various details, combine them into ONE pump entry
- Look for indicators like "Pump A", "Pump B", "Set 1", "Set 2", or different specification values

For each DISTINCT pump found, extract the following specifications (if available):

**Performance Specifications:**
- pump_type (e.g., centrifugal, submersible, vertical, horizontal, multistage, end suction)
- flow_rate (with units like GPM, LPM, m³/h, L/s, gal/min)
- head (total differential head with units like m, ft, bar, PSI, kPa)
- efficiency (efficiency at BEP, e.g., "85%", "90%")
- npshr (Net Positive Suction Head Required with units like m, ft)
- power (rated power with units like HP, kW)
- speed (with units like RPM)

**Electrical Specifications:**
- voltage (e.g., "460V", "380V", "415V")
- frequency (e.g., "50 Hz", "60 Hz")
- driver_type (e.g., "electric motor", "diesel engine", "VFD")

**Material Specifications:**
- casing_material (e.g., "cast iron", "stainless steel", "bronze")
- impeller_material (e.g., "cast iron", "stainless steel", "bronze")
- shaft_material (e.g., "stainless steel", "carbon steel")

**Standards & Compliance:**
- applicable_standard (e.g., "API 610", "ISO 2858", "ANSI B73.1")
- secondary_standard (any additional standards mentioned)

**Operating Conditions:**
- operating_temperature (e.g., "up to 200°F", "90°C max", "-20°C to 120°C")
- design_pressure (e.g., "150 PSI", "10 bar", "16 kg/cm²")

**Other Specifications:**
- quantity (number of units, e.g., "2", "3")
- size (diameter with units like mm, inch, e.g., "6 inch", "150 mm")
- connection_size (suction/discharge sizes, e.g., "4 inch suction, 3 inch discharge")

Return ONLY a JSON array of pump objects. Each pump object should have the specifications as keys.
If a specification is not found, omit that key (do not use null or empty string).
If no pumps are found, return an empty array [].

Example format:
[
  {{
    "pump_type": "horizontal end suction centrifugal",
    "flow_rate": "500 GPM",
    "head": "150 ft",
    "efficiency": "85%",
    "npshr": "10 ft",
    "power": "50 HP",
    "speed": "1750 RPM",
    "voltage": "460V",
    "frequency": "60 Hz",
    "driver_type": "electric motor",
    "casing_material": "cast iron",
    "impeller_material": "bronze",
    "shaft_material": "stainless steel",
    "applicable_standard": "ANSI B73.1",
    "operating_temperature": "up to 200°F",
    "design_pressure": "150 PSI",
    "quantity": "2",
    "size": "6 inch"
  }}
]

Text to analyze:
{combined_text}

JSON output:
"""
            
            try:
                # Call Gemini
                response = self.model.generate_content(prompt)
                response_text = response.text.strip()
                
                # Extract JSON from response (handle markdown code blocks)
                json_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response_text, re.DOTALL)
                if json_match:
                    json_str = json_match.group(1)
                else:
                    # Try to find JSON array directly
                    json_match = re.search(r'\[.*?\]', response_text, re.DOTALL)
                    if json_match:
                        json_str = json_match.group(0)
                    else:
                        json_str = '[]'
                
                # Parse JSON
                extracted_pumps = json.loads(json_str)
                
                # Add each pump with metadata
                for pump_spec in extracted_pumps:
                    if pump_spec:  # Skip empty objects
                        pumps.append({
                            'chunk_ids': chunk_ids,  # List of chunk IDs in this group
                            'section_header': first_chunk.get('header', 'N/A'),
                            'raw_text': combined_text,
                            'specifications': pump_spec,
                            'extraction_method': 'gemini'
                        })
                
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse JSON from Gemini response for chunk group {chunk_ids}: {e}")
                print(f"Response was: {response_text[:200]}...")
                # Fallback to regex extraction
                fallback_pump = self._extract_with_regex(combined_text, chunk_ids[0])
                if fallback_pump:
                    fallback_pump['chunk_ids'] = chunk_ids
                    fallback_pump['section_header'] = first_chunk.get('header', 'N/A')
                    pumps.append(fallback_pump)
                    
            except Exception as e:
                print(f"Warning: Gemini extraction failed for chunk group {chunk_ids}: {e}")
                # Fallback to regex extraction
                fallback_pump = self._extract_with_regex(combined_text, chunk_ids[0])
                if fallback_pump:
                    fallback_pump['chunk_ids'] = chunk_ids
                    fallback_pump['section_header'] = first_chunk.get('header', 'N/A')
                    pumps.append(fallback_pump)
        
        return pumps
    
    def _extract_with_regex(self, text: str, chunk_id: int) -> Optional[Dict]:
        """
        Fallback regex-based extraction.
        
        Args:
            text: Text to extract from
            chunk_id: ID of the chunk
            
        Returns:
            Pump info dictionary or None
        """
        pump_info = {
            'chunk_id': chunk_id,
            'raw_text': text,
            'specifications': {},
            'extraction_method': 'regex_fallback'
        }
        
        patterns = {
            # Performance Specifications
            'flow_rate': r'(?:flow\s*rate|discharge|capacity)[:\s]*([0-9.,]+\s*(?:gpm|lpm|m3/h|m³/h|l/s|gal/min))',
            'head': r'(?:head|total\s*differential\s*head|tdh|pressure)[:\s]*([0-9.,]+\s*(?:m|ft|bar|psi|kpa))',
            'efficiency': r'(?:efficiency|eff\.?)[:\s]*([0-9.,]+\s*%)',
            'npshr': r'(?:npsh|npshr|npsh\s*required)[:\s]*([0-9.,]+\s*(?:m|ft))',
            'power': r'(?:power|motor\s*power|rated\s*power)[:\s]*([0-9.,]+\s*(?:hp|kw|kilowatt))',
            'speed': r'(?:speed|rpm)[:\s]*([0-9.,]+\s*(?:rpm))',
            
            # Pump Type
            'pump_type': r'(centrifugal|submersible|vertical|horizontal|multistage|single\s*stage|end\s*suction)',
            
            # Electrical Specifications
            'voltage': r'(?:voltage|volt)[:\s]*([0-9.,]+\s*(?:v|volt|volts))',
            'frequency': r'(?:frequency|freq\.?)[:\s]*([0-9.,]+\s*(?:hz|hertz))',
            'driver_type': r'(electric\s*motor|diesel\s*engine|vfd|variable\s*frequency\s*drive)',
            
            # Material Specifications
            'casing_material': r'(?:casing\s*material|casing)[:\s]*(cast\s*iron|stainless\s*steel|bronze|carbon\s*steel|ductile\s*iron)',
            'impeller_material': r'(?:impeller\s*material|impeller)[:\s]*(cast\s*iron|stainless\s*steel|bronze|carbon\s*steel)',
            'shaft_material': r'(?:shaft\s*material|shaft)[:\s]*(stainless\s*steel|carbon\s*steel|alloy\s*steel)',
            
            # Standards
            'applicable_standard': r'(?:standard|applicable\s*standard)[:\s]*(api\s*610|iso\s*2858|ansi\s*b73\.1|din\s*24255|is\s*[0-9]+)',
            'secondary_standard': r'(?:secondary\s*standard|additional\s*standard)[:\s]*([a-z0-9\s\.]+)',
            
            # Operating Conditions
            'operating_temperature': r'(?:operating\s*temperature|temperature|temp\.?)[:\s]*([0-9.,\-]+\s*(?:°f|°c|f|c|deg\s*f|deg\s*c))',
            'design_pressure': r'(?:design\s*pressure|max\s*pressure)[:\s]*([0-9.,]+\s*(?:psi|bar|kpa|kg/cm²))',
            
            # Other
            'quantity': r'(?:quantity|qty|no\.|number)[:\s]*([0-9]+)',
            'size': r'(?:size|diameter)[:\s]*([0-9.,]+\s*(?:mm|inch|in|"))',
            'connection_size': r'(?:connection|suction|discharge)[:\s]*([0-9.,]+\s*(?:mm|inch|in|"))',
        }
        
        for spec_name, pattern in patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                pump_info['specifications'][spec_name] = matches[0] if len(matches) == 1 else matches
        
        return pump_info if pump_info['specifications'] else None
    
    def process_document(self, file_path: str, output_path: str = None) -> Dict:
        """
        Complete pipeline to process tender document using Gemini.
        
        Args:
            file_path: Path to markdown file
            output_path: Optional path to save results as JSON
            
        Returns:
            Dictionary with processing results
        """
        print(f"Reading document: {file_path}")
        text = self.read_markdown(file_path)
        
        print(f"Chunking document (strategy={self.chunking_strategy_name})")
        chunks = self.chunk_document(text)
        print(f"Created {len(chunks)} chunks")
        
        print("Tagging chunks with keyword and Gemini semantic search...")
        tagged_chunks = self.tag_chunks(chunks)
        pump_chunks = [c for c in tagged_chunks if c['is_pump_related']]
        print(f"Found {len(pump_chunks)} pump-related chunks")
        
        print("Extracting pump details with Gemini...")
        pumps = self.extract_pump_details_with_gemini(tagged_chunks)
        print(f"Extracted details for {len(pumps)} pump entries")
        
        results = {
            'total_chunks': len(chunks),
            'pump_related_chunks': len(pump_chunks),
            'extracted_pumps': pumps,
            'tagged_chunks': tagged_chunks,
            'models_used': {
                'embedding': self.embedding_model,
                'generation': self.generation_model
            }
        }
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Results saved to: {output_path}")
        
        return results


def main():
    """Example usage."""
    # Load environment variables
    load_dotenv()
    
    # Get API key from environment variable
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("Error: Please set GOOGLE_API_KEY environment variable")
        print("Get your API key from: https://makersuite.google.com/app/apikey")
        print("\nYou can set it by:")
        print("1. Creating a .env file with: GOOGLE_API_KEY=your_key_here")
        print("2. Or export GOOGLE_API_KEY=your_key_here")
        return
    
    # Get optional configuration from environment
    embedding_model = os.getenv('GEMINI_EMBEDDING_MODEL', 'models/embedding-001')
    generation_model = os.getenv('GEMINI_GENERATION_MODEL', 'gemini-1.5-flash')
    chunk_size = int(os.getenv('DEFAULT_CHUNK_SIZE', '1000'))
    overlap = int(os.getenv('DEFAULT_OVERLAP', '100'))
    chunking_strategy = os.getenv('DEFAULT_CHUNKING_STRATEGY', 'markdown')
    semantic_threshold = float(os.getenv('DEFAULT_SEMANTIC_THRESHOLD', '0.7'))
    
    print(f"Configuration loaded from environment:")
    print(f"  Embedding Model: {embedding_model}")
    print(f"  Generation Model: {generation_model}")
    print(f"  Chunk Size: {chunk_size}")
    print(f"  Chunking Strategy: {chunking_strategy}")
    print(f"  Semantic Threshold: {semantic_threshold}")
    print()
    
    # Initialize processor with Gemini
    processor = GeminiTenderDocumentProcessor(
        api_key=api_key,
        chunk_size=chunk_size,
        overlap=overlap,
        chunking_strategy=chunking_strategy,
        embedding_model=embedding_model,
        generation_model=generation_model,
        semantic_threshold=semantic_threshold
    )
    
    # Process document
    results = processor.process_document(
        file_path='tender_document.md',
        output_path='pump_extraction_results_gemini.json'
    )
    
    # Print summary
    print("\n" + "="*60)
    print("EXTRACTION SUMMARY (Gemini-powered)")
    print("="*60)
    print(f"Total chunks: {results['total_chunks']}")
    print(f"Pump-related chunks: {results['pump_related_chunks']}")
    print(f"Pumps extracted: {len(results['extracted_pumps'])}")
    print(f"Embedding model: {results['models_used']['embedding']}")
    print(f"Generation model: {results['models_used']['generation']}")
    
    # Print pump details
    print("\n" + "="*60)
    print("EXTRACTED PUMP DETAILS")
    print("="*60)
    for i, pump in enumerate(results['extracted_pumps'], 1):
        print(f"\nPump #{i} (from chunk {pump['chunk_id']}):")
        print(f"Extraction method: {pump.get('extraction_method', 'unknown')}")
        print(f"Specifications:")
        for spec, value in pump['specifications'].items():
            print(f"  - {spec}: {value}")


if __name__ == "__main__":
    main()
