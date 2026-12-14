import asyncio
import argparse
import datetime
from dataclasses import dataclass
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
# from collections.abc import AsyncIterable
import uvicorn

from src.optimus import Optimus
from src.log import log_error, log_internal_event
from src.utils import Task

parser = argparse.ArgumentParser(
    prog="optimus",
    description="Automatic optimization of text artifacts according to predefined criteria"
)
# run_mode = parser.add_mutually_exclusive_group(required=True)
# run_mode.add_argument('-f', '--file', help="source file")
# parser.add_argument('-d', '--dir', help='Where to save the prompt files', required=False)
# parser.add_argument('-c', '--criteria', help='criteria', action='append')
# parser.add_argument('-l', '--learn', action='store_true', help='enable learn mode')
parser.add_argument('-f', '--file', help='Tasks file to load', required=False)
parser.add_argument('-a', '--approval', action='store_true', help='Enable tool approval')
parser.add_argument('-c', '--context-segmentation', action='store_true', help='Enable context segmentation')
args = parser.parse_args()

app = FastAPI()
app.frontend("/", directory="src/dist")

optimus = Optimus(filepath=args.file, approval=args.approval, context_segmentation=args.context_segmentation)

@app.get("/health")
async def health():
    """State the health of the backend"""
    return {"status": "ok"}

@dataclass
class TaskPayload():
    """Valid payload for POST requests at /tasks"""
    task: str               # title of the task, used as key in the tasks database
    dependencies: list[str]
    tip: str = None         # optional additional user nudge

@app.post("/tasks")
async def create_task(task: TaskPayload):
    """Create a new task"""
    result = optimus.plant(task=task.task, deps=task.dependencies)
    if result is not None:
        raise HTTPException(status_code=409, detail=result)

@app.post("/tasks/{name}/run")
async def run_task(name: str):
    """Update a task and run it"""
    if optimus.state.job is not None and not optimus.state.job.done():
        # For now, only one concurrent root task is allowed
        raise HTTPException(status_code=409, detail=f"Busy with task: [{optimus.state.parent.title}]")
    elif any([task.status == "consolidating" for title,task in optimus.state.tasks.items()]):
    # optimus.state.tasks.get(name) and optimus.state.tasks[name]["state"] == "sleeping":
        raise HTTPException(status_code=409, detail="Busy consolidating tasks.")
    else:
        # log_internal_event(f"Triggering Optimus")
        optimus.state.job = asyncio.create_task(optimus.reap(name))
@app.post("/pause")
async def pause():
    if optimus.state.job is not None and not optimus.state.job.done():
        optimus.state.paused = True
    else:
        raise HTTPException(status_code=409, detail="Nothing to pause.")
@app.post("/resume")
async def resume():
    if optimus.state.job is None or optimus.state.job.done():
        raise HTTPException(status_code=409, detail="Nothing to resume.")
    else:
        optimus.state.paused = False
        optimus.state.control_event.set()   # signal any waiting coroutines 
@app.post("/cancel")
async def cancel_tasks():
    """Stop the currently running job"""
    if optimus.state.job is None or optimus.state.job.done():
        raise HTTPException(status_code=404, detail="Optimus is idle.")
    else:
        await optimus.stop()
        # optimus.state.job.cancel()
        # # Let it observe CancelledError and run its own cleanup
        # await asyncio.gather(optimus.state.job, return_exceptions=True)
        # optimus.state.job = None
        # # Clean up after cancellation
        # log_internal_event("[BACKEND] Cleaning up after client cancellation.")
        # optimus.state.situation = {}
        # optimus.state.tokens = asyncio.Queue()
        # for title,task in optimus.state.tasks.items():
        #     if task.get("state") == "awake":
        #         task["state"] = "sleeping"

@app.put("/tasks")
async def update_task(task: TaskPayload):
    """Override dependencies and tip for a task"""
    result = optimus.graft(task=task.task, deps=task.dependencies)
    if result is not None:
        raise HTTPException(status_code=404, detail=result)
    if task.tip:
        # # Regenerate temporary task to satisfy grow
        # temp_task = Task(
        #     title=task.task,
        #     # Grab existing specs from historical memory
        #     task=optimus.state.tasks[task.task]["kind"],
        #     kind=optimus.state.tasks[task.task]["kind"],
        #     ttl=optimus.state.tasks[task.task]["ttl"]
        # )
        # await optimus.grow(task=temp_task, new_examples=[task.tip])
        await optimus.grow(new_examples=[task.tip])

@app.delete("/tasks/{name}")
async def delete_task(name: str):
    """Delete a task"""
    result = optimus.prune(name)
    if result is not None:
        raise HTTPException(status_code=404, detail=result)

@app.get("/tasks/stream/actions", response_class=EventSourceResponse)
async def stream_actions():
    """Resume streaming of actions in current job"""
    if optimus.state.job is None or optimus.state.job.done():
        raise HTTPException(status_code=404, detail="Optimus is idle.")
    else:
        # Pick up queue and start streaming all there is
        while True:
            # chunk = await optimus.state.tokens.get()
            chunk = await optimus.state.actions.get()
            if chunk:
                # yield ServerSentEvent(data=chunk["data"].chunk, event=chunk["task"])
                yield ServerSentEvent(data=chunk["data"], event=chunk["task"])
            else:
                break

@app.get("/tasks/stream/tokens", response_class=EventSourceResponse)
async def stream_tokens():
    """Resume streaming of tokens in current job"""
    if optimus.state.job is None or optimus.state.job.done():
        raise HTTPException(status_code=404, detail="Optimus is idle.")
    else:
        # Pick up queue and start streaming all there is
        while True:
            chunk = await optimus.state.tokens.get()
            if chunk:
                # yield ServerSentEvent(data=chunk["data"].chunk, event=chunk["task"])
                yield ServerSentEvent(data=chunk["data"], event=chunk["task"])
            else:
                break


@app.get("/tasks")
async def engine_metadata():
    """Get engine metadata"""
    return {
        # "session": optimus.state.session,
        "tasks": [
            {
                "timestamp": task.timestamp,
                "title": task.title,
                "task": task.task,
                "kind": task.kind,
                "status": task.status,
                "imports": [imported_task.title for imported_task in task.imports],
                "has_output": task.output is not None,
                "output": task.output,
                # "memory_count": len(task.memory)
            }
            for title, task in optimus.state.tasks.items()
        ],
        "root": optimus.state.root.title if optimus.state.root is not None else None,
        "paused": optimus.state.paused,
        # "situation": optimus.state.situation,
        "error": optimus.state.error,
        "metrics": optimus.state.metrics
    }

# @app.get("/tasks/{title}")
# async def tasks_preview(title: str):
#     """Get tasks preview"""
#     if optimus.state.tasks.get(title) is None:
#         raise HTTPException(status_code=404, detail=f"Task [{title}] does not exist.")
#     task = optimus.state.tasks[title]
#     return {
#         "title": task.title,
#         "task": task.task,
#         "kind": task.kind,
#         "status": task.status,
#         "timestamp": task.timestamp,
#         "output": task.output,
#         "memory": task.memory[-50:],
#         "imports": [imported_task.title for imported_task in task.imports]
#     }

# @app.get("/tasks/{title}/memory")
# async def tasks_dump(title: str):
#     """Get tasks dump"""
#     if optimus.state.tasks.get(title) is None:
#         raise HTTPException(status_code=404, detail=f"Task [{title}] does not exist.")
#     task = optimus.state.tasks[title]
#     return {
#         "title": task.title,
#         "task": task.task,
#         "kind": task.kind,
#         "state": task.status,
#         "timestamp": task.timestamp,
#         "output": task.output,
#         "memory": task.memory,
#         "imports": [imported_task.title for imported_task in task.imports]
#     }


# @app.post("/review")
# async def review_situation(review: dict):
@app.post("/chat")
async def send_message(message: dict):
    """Route a user message according to the current state of the optimus engine"""

    # 1. If there's a situation going on, resolve it
    if optimus.state.situation is not None:
        if (
            optimus.state.situation.get("type") in
            ["tool-approval", "question"]
        ):
            optimus.state.resolution = message.get("message")
            # signal any coroutines awaiting on this
            optimus.state.situation_event.set()
        elif optimus.state.situation.get("type") == "review":
            if message.get("message") and message.get("order") and message["order"] in ["stop", "retry", "pivot"]:
                optimus.state.resolution = message
                optimus.state.situation_event.set()
            else:
                raise HTTPException(status_code=403, detail='Review needs {"message": "...", "order": "stop|pivot|retry"},')
    elif message.get("message") is not None:
        user_message = message.get("message")
        # 2. If there's a task running, append memory with user remarks (steering)
        if optimus.state.job is not None and not optimus.state.job.done():
            optimus.state.memory.append({
                "task": optimus.state.current.title,
                "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                "source": "user",    # used when applying mask to working memory
                "input": optimus.state.current.task,
                "output": user_message,
                "procedural": True
            })
        # 3. If the engine is idle, start a new job
        else:
            optimus.state.job = asyncio.create_task(optimus.reap(user_message))

    # # # # if (
    # # # #     optimus.state.situation.get("type") in
    # # # #     ["tool-approval", "question", "review"]
    # # # # ):
    # # # #     optimus.state.resolution = review.get("review")
    # # # #     optimus.state.situation_event.set()
    # # # # else:
    # # # #     # If there are no pending situation, review trigger an instruction update and a task restart
    # # # #     # This is called steering
    # # # #     log_internal_event(f"[BACKEND] No pending situations, steering agents with: [{review.get('review')}].")
    # # # #     # 1. Stop current job
    # # # #     # await cancel_tasks()
    # # # #     # await optimus.stop()
    # # # #     # 2. Refine parent task and current task
    # # # #     await optimus.grow(new_examples=[review.get("review")])
    # # # #     # await optimus.grow(task=optimus.state.parent, new_examples=[review.get("review")])
    # # # #     # await optimus.grow(task=optimus.state.current, new_examples=[review.get("review")])
    # # # #     # 3. Re-run task
    # # # #     # return await run_task(name=root_task)
    # # # #     # optimus.state.tasks[optimus.state.parent.title]["tips"] += [
    # # # #     #     review.get("review")
    # # # #     # ]

@app.get("/chat")
async def chat():
    """Apply a memory mask that emulates a chat"""
    if optimus.state.root is not None:
        messages = [
            {
                "timestamp": item["timestamp"],
                "role": item["source"],
                "content": item["input"] if item.get("source") == "world" else item["output"]
                # "content": f"# {item["input"]} if item.get("source") == "world" else item["output"]
            }
            for item in optimus.state.memory
            if (
                # memories after current root has started
                datetime.datetime.fromisoformat(item.get("timestamp")) >= datetime.datetime.fromisoformat(optimus.state.root.timestamp)
                # only observations, reports and user reviews
                and item.get("source") in ["agent", "world", "user"]
            )
        ]
        if optimus.state.situation is not None:
            # Append situation to current messages
            messages.append({
                "role": "situation",
                "content": optimus.state.situation
            })
    else:
        messages = []
    return {
        "messages": messages
    }

# @app.get("/", response_class=HTMLResponse)
# async def home_page():
#     """Frontend Home Page"""
#     with open("index.html", 'r', encoding="utf-8") as homepage:
#         return homepage.read()

# For reference:
# @app.post("/tasks/{task_id}")
# async def create_task(
#     task_id: int,                       # path param
#     task: TaskRequest,                  # body (Pydantic model or dataclass)
#     stream_verbose: bool = False,       # query param
# ):

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False)
