import asyncio, sys, websockets
fid = sys.argv[1]
async def main():
    uri = f"ws://127.0.0.1:8000/api/ws/ingest?file_id={fid}"
    async with websockets.connect(uri) as ws:
        while True:
            print(await ws.recv())
asyncio.run(main())
