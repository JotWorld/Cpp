# client.py
import grpc
import numpy as np
from grpc_files.grpc_gen import planner_pb2, planner_pb2_grpc

def run():
    # Загрузим карту
    grid = np.load("maps/map4.npy")

    # Упакуем её в MapRequest
    req = planner_pb2.MapRequest()
    for row in grid.tolist():
        r = req.rows.add()
        r.cells.extend(row)

    # Создаём канал к серверу gRPC из пакета grpc, а не grpc_files
    with grpc.insecure_channel('localhost:50051') as channel:
        stub = planner_pb2_grpc.CoveragePlannerStub(channel)
        stub.Plan(req)  # сервер выполнит планирование, ответ пустой

    print("Map sent to server")

if __name__ == '__main__':
    run()
