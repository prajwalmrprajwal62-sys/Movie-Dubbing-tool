"""
Translation and Emotion Inference Module.

This module translates source text into the target language and simultaneously 
infers the emotion from the context using Gemini 2.5 Flash API (with Groq fallback).
"""

import os
import json
import time
import logging
import re
from dataclasses import dataclass
from typing import List, Dict, Optional, Any
from pathlib import Path

import google.generativeai as genai
try:
    from groq import Groq
except ImportError:
    Groq = None  # Groq is optional fallback — translator works fine with just Gemini

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class TranslatedSegment:
    original_text: str
    translated_text: str
    emotion: str
    confidence: str
    target_duration: float
    estimated_spoken_duration: float

def estimate_spoken_duration(text: str, language: str) -> float:
    """
    Estimates speaking time from character/syllable count.
    This helps ensure the dub will fit in the allotted time.
    """
    if not text:
        return 0.0
        
    # Roughly, Hindi is spoken at ~11 chars/sec, English at ~15 chars/sec
    chars_per_sec = 11 if language.lower() in ('hi', 'hindi', 'hinglish') else 15
    
    # Strip excessive punctuation and spaces for a cleaner estimate
    clean_text = re.sub(r'[^\w\s]', '', text)
    return len(clean_text) / chars_per_sec

def build_prompt(batch: List[Dict], target_language: str, tighter_constraint: bool = False) -> str:
    """
    Constructs the prompt for the LLM to translate and infer emotion.
    Uses BOLLYWOOD MOVIE style Hindi-English, NOT textbook Hindi.
    """
    constraint_note = ""
    if tighter_constraint:
        constraint_note = "\nWARNING: PREVIOUS TRANSLATION WAS TOO LONG. MAKE IT EXTREMELY CONCISE. SHORTEN IT."

    lang_instruction = """
LANGUAGE STYLE: Bollywood Movie Hindi-English Mix (Hinglish).
Think: 3 Idiots, Dil Chahta Hai, Doraemon Hindi dub, Shin-chan Hindi dub.
NOT: News anchors, NOT textbooks, NOT Punjabi-heavy, NOT pure Hindi.

ABSOLUTE RULES:

1. NEVER translate these English words to Hindi. Keep them EXACTLY in English:
   phone, call, office, business, meeting, boyfriend, girlfriend, sorry, 
   please, thank you, ok, okay, bye, college, principal, school, data, 
   accident, hospital, doctor, engineer, plan, idea, problem, tension, 
   chance, time, money, job, love, friend, family, uncle, aunty, sir, 
   madam, help, ready, start, stop, sure, nice, cool, done, right, wrong, 
   happy, sad, boss, company, interview, car, bus, bike, ticket, hotel,
   restaurant, bill, customer, delivery, order, marriage, divorce, police,
   station, report, case, file, paper, exam, result, pass, fail, mood,
   feeling, option, choice, depend, manage, adjust, tension, stress,
   relax, chill, party, date, hangout, trip, plan, cancel, confirm,
   message, reply, block, delete, update, status, online, offline,
   boring, interesting, serious, simple, complicated, perfect, waste.

2. If an English word exists in the ORIGINAL Telugu dialogue, ALWAYS keep it in English.

3. Keep ALL character names and place names EXACTLY as they are.

4. Use SIMPLE Hindi words only. If a Hindi word is hard or formal, use English instead.
   A 15-year-old should understand every single word instantly.

5. Mix Hindi and English naturally, like real urban Indians talk:
   GOOD: "Yaar, uska phone aaya tha. Kuch business meeting hai office mein."
   GOOD: "Sorry boss, mujhe late ho gaya. Traffic problem tha."
   GOOD: "Tension mat le, sab manage ho jayega."
   BAD: "मित्र, उसका दूरभाष आया था। कुछ व्यापारिक बैठक है कार्यालय में।"
   BAD: "क्षमा करें, मुझे विलम्ब हो गया।"

6. Write Hindi words in Devanagari, English words in Latin script.

7. Keep sentences SHORT and punchy. One thought = one sentence.
"""

    duration_instruction = """
DURATION RULE:
- Hindi-English mix is spoken at approximately 12-14 characters per second.
- For each segment, calculate: MAX_CHARACTERS = Target Duration x 12
- Your translation MUST be SHORTER than MAX_CHARACTERS.
- If the original sentence is long, SIMPLIFY the meaning. Don't try to 
  translate every word. Capture the INTENT in fewer words.
- Short is better than accurate-but-too-long.
"""

    prompt = f"""You are dubbing a Telugu movie for a young Indian viewer who speaks 
Hindi, Kannada, and English. Your goal is MAXIMUM UNDERSTANDING — the viewer 
should instantly get what each character is saying without rewinding.

{lang_instruction}

{duration_instruction}

REQUIREMENTS:
1. The translation MUST be spoken comfortably within the 'Target Duration'. Be CONCISE.
2. Infer emotion from context. Choose ONE: [angry, sad, happy, fearful, neutral, 
   surprised, disgusted, whispering, shouting, teasing, reflective, urgent]
3. Output ONLY a JSON array. No markdown, no explanation.
{constraint_note}

Input Segments:
"""
    for i, seg in enumerate(batch):
        target_dur = seg.get('duration', 0.0)
        max_chars = int(target_dur * 12)
        prompt += f"Segment {i}:\n"
        prompt += f"- Original Text: '{seg.get('text', '')}'\n"
        prompt += f"- Target Duration: {target_dur} seconds (MAX {max_chars} characters)\n"
        prompt += f"- Speaker: {seg.get('speaker', 'Unknown')}\n"
        if seg.get('prev_line'):
            prompt += f"- Previous Line Context: '{seg['prev_line']}'\n"
        if seg.get('next_line'):
            prompt += f"- Next Line Context: '{seg['next_line']}'\n"
        prompt += "\n"

    prompt += """
Expected JSON format:
[
  {
    "translated_text": "...",
    "emotion": "...",
    "confidence_note": "high/medium/low"
  }
]
"""
    return prompt

def _extract_json_array(text: str) -> List[Dict]:
    """Helper to extract JSON array from LLM response which might include markdown."""
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    return json.loads(text)

def call_gemini(prompt: str) -> List[Dict]:
    """Calls Gemini 2.5 Flash API."""
    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set")
        
    genai.configure(api_key=api_key)
    # Using gemini-2.5-flash as specified
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    # We don't want to leave massive models loaded on GPU if it was local, but this is an API.
    # We still follow the instruction for heavy models even if inapplicable to API, 
    # to be defensively compliant with instructions.
    
    response = model.generate_content(prompt)
    result = _extract_json_array(response.text)
    
    del model
    # Explicit GPU memory management just in case genai uses anything local
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
        
    return result

def call_groq(prompt: str) -> List[Dict]:
    """Fallback to Groq API."""
    api_key = os.environ.get('GROQ_API_KEY')
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable not set")
        
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model="llama3-70b-8192", # Default large model for general tasks
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    return _extract_json_array(completion.choices[0].message.content)

def process_batch(batch: List[Dict], target_language: str, use_groq: bool = False) -> List[TranslatedSegment]:
    """Processes a single batch of segments."""
    prompt = build_prompt(batch, target_language)
    
    try:
        if use_groq:
            results = call_groq(prompt)
        else:
            results = call_gemini(prompt)
    except Exception as e:
        logger.error(f"Error calling API (use_groq={use_groq}): {e}")
        if not use_groq:
            logger.info("Falling back to Groq...")
            results = call_groq(prompt)
        else:
            raise e
            
    if len(results) != len(batch):
        logger.warning(f"Response length mismatch. Expected {len(batch)}, got {len(results)}. Truncating/padding.")
        
    final_segments = []
    for i, orig_seg in enumerate(batch):
        # Handle cases where API returns fewer results than expected
        if i < len(results):
            res = results[i]
        else:
            res = {"translated_text": "", "emotion": "neutral", "confidence_note": "low"}
            
        trans_text = res.get('translated_text', '')
        emotion = res.get('emotion', 'neutral')
        conf = res.get('confidence_note', 'low')
        dur = orig_seg.get('duration', 0.0)
        est = estimate_spoken_duration(trans_text, target_language)
        
        # Retry logic: if estimated duration is significantly longer than target
        if est > dur * 1.3 and dur > 0:
            logger.info(f"Segment translation too long ({est:.2f}s > {dur:.2f}s). Retrying tighter constraint.")
            retry_prompt = build_prompt([orig_seg], target_language, tighter_constraint=True)
            try:
                if use_groq:
                    retry_res = call_groq(retry_prompt)[0]
                else:
                    retry_res = call_gemini(retry_prompt)[0]
                    
                trans_text = retry_res.get('translated_text', trans_text)
                emotion = retry_res.get('emotion', emotion)
                conf = retry_res.get('confidence_note', conf)
                est = estimate_spoken_duration(trans_text, target_language)
                logger.info(f"Retry complete. New estimated duration: {est:.2f}s")
            except Exception as retry_e:
                logger.error(f"Retry failed: {retry_e}")
                
        final_segments.append(TranslatedSegment(
            original_text=orig_seg.get('text', ''),
            translated_text=trans_text,
            emotion=emotion,
            confidence=conf,
            target_duration=dur,
            estimated_spoken_duration=est
        ))
        
    return final_segments

def translate_segments(segments: List[Dict], target_language: str = 'hi', batch_size: int = 25) -> List[TranslatedSegment]:
    """
    Main function to translate segments and infer emotion in batches.
    
    Args:
        segments: List of dicts, each containing 'text', 'duration', 'speaker', 'prev_line', 'next_line'
        target_language: The language to translate into (e.g., 'hi' or 'en')
        batch_size: Number of segments to process per API call (20-30 recommended)
        
    Returns:
        List of TranslatedSegment objects.
    """
    results = []
    
    # Check APIs
    use_groq = False
    if not os.environ.get('GEMINI_API_KEY'):
        logger.warning("GEMINI_API_KEY not found. Defaulting to Groq.")
        use_groq = True
        
    for i in range(0, len(segments), batch_size):
        batch = segments[i:i+batch_size]
        logger.info(f"Processing batch {i//batch_size + 1} of {(len(segments)-1)//batch_size + 1} ({len(batch)} segments)...")
        
        try:
            batch_results = process_batch(batch, target_language, use_groq)
            results.extend(batch_results)
        except Exception as e:
            logger.error(f"Failed to process batch {i//batch_size + 1}: {e}")
            
        # Rate limiting: 4-second delay between batches to stay under 15 RPM
        if i + batch_size < len(segments):
            logger.info("Sleeping for 4 seconds to respect rate limits...")
            time.sleep(4)
            
    return results

if __name__ == "__main__":
    # Standalone testing
    os.environ['GEMINI_API_KEY'] = 'dummy_key_for_testing' # replace with real key to test
    
    sample_segments = [
        {
            "text": "Are you kidding me right now?",
            "duration": 2.5,
            "speaker": "SPEAKER_01",
            "prev_line": "I lost the tickets.",
            "next_line": "I'm sorry, I looked everywhere."
        },
        {
            "text": "I'm sorry, I looked everywhere.",
            "duration": 3.0,
            "speaker": "SPEAKER_02",
            "prev_line": "Are you kidding me right now?",
            "next_line": "Well find them!"
        }
    ]
    
    logger.info("Testing translator module...")
    try:
        # This will fail with a dummy key, but tests the pipeline structure
        translated = translate_segments(sample_segments, target_language='hi', batch_size=2)
        for t in translated:
            logger.info(f"Result: {t}")
    except Exception as e:
        logger.error(f"Test failed as expected with dummy key: {e}")
