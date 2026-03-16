import os
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
import json

from smolagents import DuckDuckGoSearchTool, InferenceClientModel, ToolCallingAgent, tool

# ── Load environment variables from .env file ──────────────────────────────────
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found. Please set it in your .env file.")

# ── Model ──────────────────────────────────────────────────────────────────────
model = InferenceClientModel(
    model_id="Qwen/Qwen2.5-32B-Instruct",
    api_key=HF_TOKEN,
)

# ── Custom Tool ────────────────────────────────────────────────────────────────
@tool
def format_itinerary(destination: str, days: int, budget: str, raw_plan: str) -> str:
    """
    Formats raw travel plan text into a clean, structured day-by-day itinerary.

    Args:
        destination: The travel destination city/country.
        days: Number of days for the trip.
        budget: Budget level (e.g., 'budget', 'mid-range', 'luxury').
        raw_plan: The raw travel information to format.

    Returns:
        A neatly formatted itinerary string.
    """
    header = f"""
╔══════════════════════════════════════════════╗
   TRAVEL PLAN: {destination.upper()}
   Duration : {days} Days
   Budget   : {budget.capitalize()}
╚══════════════════════════════════════════════╝
"""
    return header + "\n" + raw_plan


# ── Specialized Sub-Agents ─────────────────────────────────────────────────────
def build_agents():
    accommodation_agent = ToolCallingAgent(
        tools=[DuckDuckGoSearchTool()],
        model=model,
        instructions="""
        You are a travel accommodation expert. When given a destination and budget:
        - Search for the best hotels, hostels, or Airbnbs
        - Mention 3 specific options with approximate price per night
        - Include neighborhood tips (which area to stay in and why)
        - Keep it concise and practical
        """,
    )

    attractions_agent = ToolCallingAgent(
        tools=[DuckDuckGoSearchTool()],
        model=model,
        instructions="""
        You are a local travel guide expert. When given a destination and number of days:
        - Search for top attractions, hidden gems, and must-do activities
        - Suggest a logical day-by-day activity flow (Day 1, Day 2, etc.)
        - Include opening hours or best time to visit if available
        - Add 1 local food/restaurant recommendation per day
        - Keep it exciting and practical!
        """,
    )

    food_agent = ToolCallingAgent(
        tools=[DuckDuckGoSearchTool()],
        model=model,
        instructions="""
        You are a foodie travel expert. When given a destination:
        - Search for must-try local dishes and street food
        - Recommend 3–5 highly rated local restaurants (not tourist traps)
        - Mention the average meal cost
        - Include one food market or food experience worth trying
        """,
    )

    tips_agent = ToolCallingAgent(
        tools=[DuckDuckGoSearchTool()],
        model=model,
        instructions="""
        You are a savvy travel budget advisor. When given a destination and budget level:
        - Search for current travel tips, visa info, and local transport options
        - Estimate daily budget breakdown (stay + food + transport + activities)
        - Give 3 money-saving travel hacks specific to that destination
        - Mention best time of year to visit and any travel warnings
        """,
    )

    master_agent = ToolCallingAgent(
        tools=[DuckDuckGoSearchTool(), format_itinerary],
        model=model,
        instructions="""
        You are a master travel planner. Your job is to combine all travel information
        into one beautiful, structured travel plan.
        - Organize everything into clear sections: Overview, Accommodation, Day-by-Day, Food, Tips & Budget
        - Be enthusiastic and helpful
        - Make the traveler feel excited about their trip!
        - Always end with a motivational travel quote
        """,
    )

    return accommodation_agent, attractions_agent, food_agent, tips_agent, master_agent


# ── Core Planning Function (sync, runs in thread) ──────────────────────────────
def plan_my_trip(destination: str, days: int = 5, budget: str = "mid-range") -> str:
    """
    Full travel planning pipeline using multiple specialized agents.
    """
    accommodation_agent, attractions_agent, food_agent, tips_agent, master_agent = build_agents()

    accommodation = accommodation_agent.run(
        f"Find the best {budget} accommodation options in {destination}"
    )

    attractions = attractions_agent.run(
        f"Plan {days} days of activities and attractions in {destination}"
    )

    food = food_agent.run(
        f"What are the must-try foods and restaurants in {destination}?"
    )

    tips = tips_agent.run(
        f"Travel tips, transport, and {budget} budget breakdown for {destination} for {days} days"
    )

    combined_info = f"""
    DESTINATION: {destination}
    DURATION: {days} days
    BUDGET: {budget}

    === ACCOMMODATION ===
    {accommodation}

    === ATTRACTIONS & ITINERARY ===
    {attractions}

    === FOOD & DINING ===
    {food}

    === TIPS & BUDGET ===
    {tips}
    """

    final_plan = master_agent.run(
        f"Create a beautiful structured travel plan using this information:\n{combined_info}"
    )

    formatted = format_itinerary(destination, days, budget, final_plan)
    return formatted


# ── FastAPI App ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Travel Planner",
    description="Multi-agent travel planning powered by smolagents + HuggingFace",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Schema ─────────────────────────────────────────────────────────────
class TripRequest(BaseModel):
    destination: str
    days: int = 5
    budget: str = "mid-range"   # "budget" | "mid-range" | "luxury"


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the interactive travel planner UI."""
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/plan-trip")
async def plan_trip(trip: TripRequest):
    """
    Plan a trip given destination, days, and budget.
    Runs the multi-agent pipeline and returns the full formatted itinerary.
    """
    # Run the blocking agent pipeline in a thread so we don't block the event loop
    result = await asyncio.to_thread(
        plan_my_trip, trip.destination, trip.days, trip.budget
    )
    return {"status": "success", "plan": result}


@app.post("/plan-trip/stream")
async def plan_trip_stream(trip: TripRequest):
    """
    Streaming version — sends progress updates as Server-Sent Events (SSE)
    so the browser can show live status updates while the agents work.
    """
    async def event_stream():
        steps = [
            ("accommodation", f"🏨 Researching {trip.budget} accommodation in {trip.destination}..."),
            ("attractions",   f"🗺️  Building your {trip.days}-day itinerary..."),
            ("food",          f"🍜 Scouting the best local food & restaurants..."),
            ("tips",          f"💡 Gathering travel tips & budget breakdown..."),
            ("assembling",    f"✨ Assembling your final travel plan..."),
        ]

        accommodation_agent, attractions_agent, food_agent, tips_agent, master_agent = build_agents()

        results = {}

        for key, message in steps:
            yield f"data: {json.dumps({'type': 'progress', 'message': message})}\n\n"
            await asyncio.sleep(0.1)   # let the SSE flush

            if key == "accommodation":
                results["accommodation"] = await asyncio.to_thread(
                    accommodation_agent.run,
                    f"Find the best {trip.budget} accommodation options in {trip.destination}",
                )
            elif key == "attractions":
                results["attractions"] = await asyncio.to_thread(
                    attractions_agent.run,
                    f"Plan {trip.days} days of activities and attractions in {trip.destination}",
                )
            elif key == "food":
                results["food"] = await asyncio.to_thread(
                    food_agent.run,
                    f"What are the must-try foods and restaurants in {trip.destination}?",
                )
            elif key == "tips":
                results["tips"] = await asyncio.to_thread(
                    tips_agent.run,
                    f"Travel tips, transport, and {trip.budget} budget breakdown for {trip.destination} for {trip.days} days",
                )
            elif key == "assembling":
                combined_info = f"""
                DESTINATION: {trip.destination}
                DURATION: {trip.days} days
                BUDGET: {trip.budget}

                === ACCOMMODATION ===
                {results['accommodation']}

                === ATTRACTIONS & ITINERARY ===
                {results['attractions']}

                === FOOD & DINING ===
                {results['food']}

                === TIPS & BUDGET ===
                {results['tips']}
                """
                final_plan = await asyncio.to_thread(
                    master_agent.run,
                    f"Create a beautiful structured travel plan using this information:\n{combined_info}",
                )
                formatted = format_itinerary(trip.destination, trip.days, trip.budget, final_plan)
                yield f"data: {json.dumps({'type': 'result', 'plan': formatted})}\n\n"
                return

        yield f"data: {json.dumps({'type': 'error', 'message': 'Something went wrong.'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── Run directly with: python main.py ─────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
