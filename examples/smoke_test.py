"""Speak a Yoruba sentence with Plotweaver, then transcribe it back.

Needs only PLOTWEAVER_API_KEY. Run: python examples/smoke_test.py
"""

import asyncio
import ssl
import wave

import aiohttp
import certifi
from dotenv import load_dotenv

from livekit import rtc
from livekit.plugins import plotweaver

TEXT = "Ẹ kú àárọ̀. Owó tí ẹ san jẹ́ ẹgbẹ̀rún méjì náírà."


async def main() -> None:
    load_dotenv()
    # certifi's CA bundle, as LiveKit's own HTTP session uses; python.org builds on macOS ship none.
    connector = aiohttp.TCPConnector(ssl=ssl.create_default_context(cafile=certifi.where()))
    async with aiohttp.ClientSession(connector=connector) as session:
        tts = plotweaver.TTS(language="yo", voice="aderonke", http_session=session)
        frames = [event.frame async for event in tts.synthesize(TEXT)]
        audio = rtc.combine_audio_frames(frames)
        with wave.open("smoke_test.wav", "wb") as out:
            out.setnchannels(audio.num_channels)
            out.setsampwidth(2)
            out.setframerate(audio.sample_rate)
            out.writeframes(audio.data.tobytes())
        print(f"spoke {audio.duration:.1f}s of Yoruba to smoke_test.wav")

        stt = plotweaver.STT(http_session=session)
        event = await stt.recognize(frames)
        heard = event.alternatives[0]
        print(f"heard ({heard.language}): {heard.text}")


if __name__ == "__main__":
    asyncio.run(main())
