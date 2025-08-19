import asyncio, websockets
FILE_ID = "4ae954de936c4de004095cb85ac7f51c6e826fe94db3788b671207d9c72941d0"
async def main():
    uri = f"ws://127.0.0.1:8000/api/ws/ingest?file_id={FILE_ID}"
    async with websockets.connect(uri) as ws:
        async for msg in ws:
            print("WS:", msg)
asyncio.run(main())
