import asyncio
import httpx
from openai import AsyncOpenAI
import os
import logging

# Configure elegant console logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ProductionPipeline")

# Initialize OpenAI Client (Make sure OPENAI_API_KEY is in your environment)
openai_client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
LRCLIB_URL = "https://lrclib.net/api/get"

# ==========================================
# MOCK DATABASE SETUP
# ==========================================
# Simulating a database holding tracks that need translation processing
MOCK_TRACK_DATABASE = [
    {
        "id": 101,
        "artist": "Bad Bunny",
        "title": "Titi Me Pregunto",
        "callback_url": "https://httpbin.org/post",  # Reliable test endpoint that mirrors back sent data
        "status": "PENDING"
    },
    {
        "id": 102,
        "artist": "Rauw Alejandro",
        "title": "Todo De Ti",
        "callback_url": "https://httpbin.org/post",
        "status": "PENDING"
    }
]

# ==========================================
# REFACTOR-SAFE PIPELINE ENGINE FUNCTIONS
# ==========================================

async def fetch_lrclib_synced(artist: str, title: str, client: httpx.AsyncClient) -> str:
    """Fetches raw timed LRC string arrays from open-source registries."""
    headers = {"User-Agent": "EnterpriseLyricsB2B/2.0.0 (contact@yourcompany.com)"}
    params = {"artist_name": artist.strip(), "track_name": title.strip()}
    
    try:
        response = await client.get(LRCLIB_URL, params=params, headers=headers, timeout=8.0)
        if response.status_code == 200:
            return response.json().get("syncedLyrics") or ""
        logger.warning(f"LRCLIB returned status code {response.status_code} for {artist} - {title}")
        return ""
    except Exception as e:
        logger.error(f"Failed to fetch lyrics from LRCLIB: {str(e)}")
        return ""

async def translate_lrc_contextually(lrc_text: str) -> str:
    """Asynchronously translates localized slang while strictly preserving original timestamps."""
    if not lrc_text.strip():
        return ""

    system_instruction = (
        "You are an enterprise-grade music localization translation system specializing in Spanish-to-English localization.\n\n"
        "TASK:\n"
        "Translate the provided raw timestamped LRC lyrics contextually into English.\n\n"
        "CRITICAL LOCALIZATION RULES:\n"
        "1. Translate regional urban street slang, idioms, and cultural metaphors (especially Puerto Rican reggaeton expressions) "
        "conceptually. Capture the true intent, energy, and urban tone rather than a literal word-for-word translation.\n"
        "2. If a line cannot be translated without losing its musical meaning entirely, provide the closest high-energy urban English equivalent.\n\n"
        "CRITICAL STRUCTURAL RULES:\n"
        "1. NEVER alter, modify, shift, or remove any timestamps (e.g., [00:12.34]). They must remain exactly intact and attached to their respective lines.\n"
        "2. Do not translate or alter metadata tags if present (e.g., [ar: Artist]).\n"
        "3. Output ONLY the translated LRC strings. Do not include introductory text, explanations, or markdown backticks."
    )

    try:
        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": lrc_text}
            ],
            temperature=0.2
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"OpenAI Translation API Error: {str(e)}")
        return ""

async def dispatch_webhook_callback(callback_url: str, payload: dict, client: httpx.AsyncClient):
    """Asynchronously returns completed payloads back to the client destination URI."""
    try:
        response = await client.post(callback_url, json=payload, timeout=15.0)
        if response.status_code in [200, 201]:
            logger.info(f"Callback successful to {callback_url} (HTTP {response.status_code})")
        else:
            logger.warning(f"Callback rejected by destination: HTTP {response.status_code}")
    except Exception as e:
        logger.error(f"Failed dispatch to {callback_url}: {str(e)}")


# ==========================================
# MAIN WORKER EXECUTION FLOW
# ==========================================

async def main():
    logger.info("Initializing Localization Pipeline Worker...")
    
    # Efficient: Instantiating a single HTTPX Client session for the lifetime of our job run
    async with httpx.AsyncClient() as shared_client:
        
        for track in MOCK_TRACK_DATABASE:
            logger.info(f"Processing Track ID {track['id']}: '{track['title']}' by {track['artist']}...")
            
            # Step 1: Query the Open-Source Sync Lyrics Database
            raw_lrc = await fetch_lrclib_synced(track['artist'], track['title'], shared_client)
            
            if not raw_lrc:
                logger.warning(f"Skipping track {track['id']}: No synced lyrics available.")
                track['status'] = "FAILED_NO_LYRICS"
                continue
                
            logger.info(f"Successfully retrieved raw LRC lines. Forwarding to AI Localization Engine...")
            
            # Step 2: Push text to OpenAI with contextual slang interpretation rules
            translated_lrc = await translate_lrc_contextually(raw_lrc)
            
            if not translated_lrc:
                logger.error(f"Skipping track {track['id']}: Translation Engine failed.")
                track['status'] = "FAILED_TRANSLATION"
                continue
                
            # Step 3: Package data array payload
            payload = {
                "track_id": track['id'],
                "artist": track['artist'],
                "title": track['title'],
                "original_lrc": raw_lrc[:200] + "... [Truncated for Payload Log]", 
                "translated_lrc": translated_lrc
            }
            
            # Step 4: Dispatch the payload back asynchronously to the listening server
            logger.info(f"Dispatching completed payload out via Webhook...")
            await dispatch_webhook_callback(track['callback_url'], payload, shared_client)
            
            # Step 5: Update local DB transaction state status
            track['status'] = "COMPLETED"
            
    logger.info("--- WORKER RUN COMPLETE ---")
    logger.info(f"Final DB States Summary: {MOCK_TRACK_DATABASE}")

# Run entry point
if __name__ == "__main__":
    # Ensure environment variables are loaded
    if not os.environ.get("OPENAI_API_KEY"):
        print("CRITICAL WARNING: Please set your OPENAI_API_KEY environment variable before running.")
    
    # Kick off the asynchronous event loop execution environment
    asyncio.run(main())