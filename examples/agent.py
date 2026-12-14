"""A LiveKit voice agent that listens and answers in Yoruba, Hausa, Igbo, Pidgin or English.

Run: python examples/agent.py console   (talk to it in your terminal)
     python examples/agent.py dev       (join it to a LiveKit room)
"""

import os

from dotenv import load_dotenv

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli
from livekit.plugins import openai, plotweaver, silero

load_dotenv()

LANGUAGE = os.environ.get("AGENT_LANGUAGE", "yo")
VOICE = os.environ.get("AGENT_VOICE", "aderonke")

INSTRUCTIONS = """You are a friendly customer support agent for a Nigerian bank.
Reply in the language the customer speaks: Yoruba, Hausa, Igbo, Nigerian Pidgin or English.
Write Yoruba with full tone marks and dotted letters, Igbo with its dotted letters and Hausa
with its hooked letters, because the voice reads exactly what you write.
Keep every reply to one or two short sentences."""

server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=plotweaver.STT(endpoint_ms=600),
        llm=openai.LLM(model=os.environ.get("LLM_MODEL", "gpt-4.1-mini")),
        tts=plotweaver.TTS(language=LANGUAGE, voice=VOICE, mode="speed"),
        turn_detection="stt",
    )
    await session.start(agent=Agent(instructions=INSTRUCTIONS), room=ctx.room)
    await session.generate_reply(instructions="Greet the customer briefly in Yoruba.")


if __name__ == "__main__":
    cli.run_app(server)
