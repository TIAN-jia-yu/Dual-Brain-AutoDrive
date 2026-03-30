# exp1: Motor car control
import os
import importlib.util as implib
import pygame
import AllMotorCtrl
import serial
import serial.tools.list_ports
import struct
import time
import threading
import queue

class Motor_ctl:
    # 设备串口名称
    device_name = 'COM3'
    # 默认波特率，无需改动
    BAUD = 115200 
    # 速度控制编码
    spd_ctl = [0x01, 0x10, 0x00, 0xF6, 0x00, 0x03, 0x06, 0x00, 0x0a, 0x00, 0x80, 0x00, 0x00, 0x9B, 0x25]
    # 👆意义： 地址 | 功能码 |寄存器地址|寄存器数量| 字节数 |方向|加速度|  速度Rpm  | 多机 | 00H |   CTC16  | 
    # 同时运行广播编码：
    sync_motion = [0x00, 0x10, 0x00, 0xFF, 0x00, 0x01, 0x02, 0x66, 0x00, 0x0D, 0x7B] 
    # 广播停止编码：
    stop = [0x00, 0x10, 0x00, 0xFE, 0x00, 0x01, 0x02, 0x98, 0x00, 0xD5, 0xDE] 
    # 读写参数是更改相电流等，不需要更改
    readparam = [0x01, 0x04, 0x00, 0x42, 0x00, 0x0f, 0x11, 0x9e]
    writeparam = [0x01, 0x10, 0x00, 0x48, 0x00, 0x0f, 0x1e] 
    # 角度控制编码 
    setang = [0x01, 0x10, 0x00, 0xFD, 0x00, 0x05, 0x0A, 0x00, 0x80, 0x00, 0x10, 0x00, 0x00, 0x0c, 0x80, 0x00, 0x00, 0xCD, 0xBB]
    # 👆意义： 地址 | 功能码 |寄存器地址|寄存器数量| 字节数 |方向|加速度|  速度Rpm  |        脉冲数       |位置模式|多机|   CTC16  | 

    # 类变量定义
    MAXRPM = 255                # 电机最大转速
    MAXCMDSIZE = 20             # 命令队列最大尺寸
    CRC16_POLYNOMIAL = 0xa001   # CRC-16生成多项式
    MOTOR_DIR = {
        0x01: 0,
        0x03: 0,
        0x02: 1,  
        0x04: 1
    }
    ctl_stop_event = threading.Event()  # 控制停止事件
    query_event = threading.Event()      # 查询事件
    
    def __init__(self):
        """初始化串口对象等属性"""
        self.ser = None
        self.minspd = 1
        self.maxspd = 40
        self.spd = 1
        self.acc = 0x5
        self.turn = 0.3
        self.task_queue = queue.Queue(maxsize=self.MAXCMDSIZE) # 命令队列

    def find_port_by_name(self,device_name):
        ports = serial.tools.list_ports.comports()
        for port in ports:
            if device_name.lower() in port.description.lower():
                return port.device
        return None
    
    """计算CRC-16校验值"""
    def calculate_crc16(self, data: bytes) -> int:
        crc = 0xFFFF  # 初始值为0xFFFF

        for byte in data:
            crc ^= byte  # 将数据字节与CRC值异或

            for _ in range(8):
                if crc & 1:
                    crc = ((crc >> 1) ^ self.CRC16_POLYNOMIAL) & 0xFFFF  # 如果最低位为1，进行位移和异或
                else:
                    crc >>= 1  # 否则只进行位移

        return crc & 0xFFFF  # 确保结果是16位

    def create_cmd(self, data):
        data_short = bytes(data[:-2])  # 去除最后两个元素并转换为字节串
        crc = self.calculate_crc16(data_short)
        crc_bytes = struct.pack('<H', crc)  # 将CRC值打包为两个字节的小端序格式
        return data_short + crc_bytes
    
    """串口通信模块"""
    # 初始化串口通信，创建并启动发送线程
    def init_motor(self, port, baudrate):
        try:
            self.ser = serial.Serial(port, baudrate, timeout=1)
            self.thread = threading.Thread(target=self.process_task)  # 线程启动后会执行process_tasks方法中的代码
            self.thread.daemon = True # 守护线程
            self.thread.start()  
        except serial.SerialException as e:
            print(f"串口初始化失败: {e}")

    # 发送命令到串口
    # TODO 1
    def send_cmd(self, bytes_data):
        if self.ser and self.ser.is_open:
            try:
                self.ser.write(bytes_data)
                print(f"[发送] {bytes_data.hex(' ').upper()}")
                return True
            except serial.SerialException as e:
                print(f"[错误] 发送失败: {e}")
                return False
        else:
            print("[警告] 串口未开启")
            return False

    # 将命令添加到命令队列
    def add_task(self, task):
        if not self.task_queue.full():
            self.task_queue.put(task)
        else:
            print("命令队列已满，无法添加新命令")

    # 从命令队列中读取命令并发送到串口
    # TODO 2
    def process_task(self):
        while not self.ctl_stop_event.is_set():
            try:
                task = self.task_queue.get(timeout=0.1)
                if callable(task):
                    task()
                else:
                    print("[警告] 非法任务，跳过")
            except queue.Empty:
                continue
    
    def car_dash(self,spd): 
        """前进"""
        tempspd = spd
        for mid in self.MOTOR_DIR:
            self.set_spd(mid, spd, 0)
            time.sleep(0.001)  # 添加0.1秒的延迟
        self.trigger_sync_motion()

    def car_fw(self,spd): 
        """前进"""
        for mid in self.MOTOR_DIR:
            self.car_speed(mid, spd, 0)
            time.sleep(0.001)  # 添加0.1秒的延迟
        self.trigger_sync_motion()

    # TODO 3
    def car_bw(self,spd):
        """后退"""
        for mid in self.MOTOR_DIR:
            self.car_speed(mid, spd, dir=1)  # 后退方向设为 dir=1
            time.sleep(0.001)
        self.trigger_sync_motion()


    def car_turn_left(self, spd):
        """左转"""
        #self.MOTOR_DIR 是 [0,1,2,3]，区分左右电机
        left_motors = dict(list(self.MOTOR_DIR.items())[:2])
        right_motors = dict(list(self.MOTOR_DIR.items())[2:])
        #设置左侧减速
        for mid in left_motors:
            if self.turn != -1:
                self.set_spd(mid, spd * self.turn, 0)
                time.sleep(0.001)
            else :
                self.set_spd(mid, spd, 1)
                time.sleep(0.001)
        for mid in right_motors:
            self.set_spd(mid, spd, 0)
            time.sleep(0.001)  # 添加0.1秒的延迟
        self.trigger_sync_motion()

    # TODO 4        
    def car_turn_right(self, spd):
        """右转"""
        left_motors = dict(list(self.MOTOR_DIR.items())[:2])
        right_motors = dict(list(self.MOTOR_DIR.items())[2:])
        for mid in left_motors:
            self.set_spd(mid, spd, 0)
            time.sleep(0.001)
        for mid in right_motors:
            if self.turn != -1:
                self.set_spd(mid, spd * self.turn, 0)
                time.sleep(0.001)
            else :
                self.set_spd(mid, spd, 1)
                time.sleep(0.001)
        self.trigger_sync_motion()

    def car_speed(self, id, spd, dir=0):
        """需要加速的启动式设置发动机速度"""
        if spd > self.MAXRPM:
            spd = 255

        cmdbin = self.spd_ctl.copy() # 复制数组
        byte_H = (int(spd) >> 8) & 0xFF
        byte_L = int(spd) & 0xFF

        # 从机地址
        cmdbin[0] = id

        # 设置方向位（dir=1 时切换方向标志）
        effective_dir = dir ^ self.MOTOR_DIR[id]
        if effective_dir == 1:
            cmdbin[7] ^= 0x01

        #速度
        cmdbin[8] = self.acc # 设置加速度值为0的时候，会直接以固定速度启动
        cmdbin[9] = byte_H
        cmdbin[10] = byte_L
        
        # 多机同步标志
        # 索引 11 写 0x01，表示此命令参与后续的同步触发
        cmdbin[11] = 0x01
        
        #print(cmdbin)
        #生成带 CRC 的最终命令帧并串口发送
        cmd = self.create_cmd(cmdbin)
        self.send_cmd(cmd)

    def car_accelerate(self, flag):
        """调整加速度"""
        for mid in self.MOTOR_DIR:
            self.car_speed(mid, self.maxspd, 0)
            time.sleep(0.001)  # 添加0.1秒的延迟
        self.trigger_sync_motion()

    def car_decelerate(self):
        """减速到0"""
        for mid in self.MOTOR_DIR:
            self.car_speed(mid, 0, 0)
            time.sleep(0.001)  # 添加0.1秒的延迟
        self.trigger_sync_motion()

    def car_turn(self):
        self.turn = -1
        print(self.turn)
        self.car_turn_right(self.maxspd)
        self.turn = 0.3

    def car_truningrate(self,flag):
        """调整偏转速率比（差速比）"""
        if self.turn == 0 and flag == -1:
            self.turn = self.turn + flag
            self.turn = round(self.turn,1)
            print("Attention:The differential rotation mode has been changed to reverse rotation mode.")
            print(f"Now the truning rate is {self.turn}.")
        elif self.turn == -1 and flag == -1:
            print("Error! You are not allowed to let the truningrate less than -1.")
            print(f"Now the truning rate is {self.turn}.")
        elif self.turn == -1 and flag == 1:
            self.turn = self.turn + flag
            self.turn = round(self.turn,1)
            print("Attention:The reverse rotation mode has been changed to differential rotation mode.")
            print(f"Now the truning rate is {self.turn}.")    
        else :
            self.turn = self.turn + flag * 0.1
            self.turn = round(self.turn,1)
            print(f"Now the truning rate is {self.turn}.Attention,when it reached 1,it would not turn!")
    
    # 关闭串口
    def close_uart(self):
        self.ctl_stop_event.set()
        cmd = self.create_cmd(self.stop)
        self.send_cmd(cmd)
        if self.thread:
            self.thread.join()
        if self.ser and self.ser.is_open:
            self.ser.close()


    """电机控制模块"""
    def set_spd(self, id, spd, dir=0):
        """无需加速的直接设置发动机速度"""
        if spd > self.MAXRPM:
            spd = 255

        cmdbin = self.spd_ctl.copy() # 复制数组
        byte_H = (int(spd) >> 8) & 0xFF
        byte_L = int(spd) & 0xFF

        # 从机地址
        cmdbin[0] = id

        # 设置方向位（dir=1 时切换方向标志）
        effective_dir = dir ^ self.MOTOR_DIR[id]
        if effective_dir == 1:
            cmdbin[7] ^= 0x01

        #速度
        cmdbin[8] = 0 # 设置加速度值为0的时候，会直接以固定速度启动
        cmdbin[9] = byte_H
        cmdbin[10] = byte_L
        
        # 多机同步标志
        # 索引 11 写 0x01，表示此命令参与后续的同步触发
        cmdbin[11] = 0x01
        
        #print(cmdbin)
        #生成带 CRC 的最终命令帧并串口发送
        cmd = self.create_cmd(cmdbin)
        self.send_cmd(cmd)
    
    def trigger_sync_motion(self):
        cmdbin = self.sync_motion.copy()
        cmd = self.create_cmd(cmdbin)
        self.send_cmd(cmd)



    # TODO 5
    def   car_control_cmd_set(self, cmd: str) -> None :
        """处理运动控制指令"""
        cmd = cmd.strip().lower()
        if cmd == "fw":
            self.add_task(lambda: self.car_fw(self.maxspd))
        elif cmd == "bw":
            self.add_task(lambda: self.car_bw(self.maxspd))
        elif cmd == "left":
            self.add_task(lambda: self.car_turn_left(self.maxspd))
        elif cmd == "right":
            self.add_task(lambda: self.car_turn_right(self.maxspd))
        elif cmd == "stop":
            self.add_task(lambda: self.car_decelerate()) # send_cmd(self.create_cmd(self.stop))
        elif cmd == "turn":
            self.add_task(lambda: self.car_turn())
        elif cmd == "go":
            self.add_task(lambda: self.car_dash(160))
        elif cmd == "skid":
            self.add_task(lambda: self.send_cmd(self.create_cmd(self.stop)))
        else:
            print(f"[警告] 未识别的控制指令：'{cmd}'")
        time.sleep(0.001)

    def car_params_set(self, cmd):
        if cmd == 'SPD+':
            self.spd = min(self.spd + 1, self.MAXRPM)
            print(f"Now the speed is {self.spd}")
        elif cmd == 'SPD-':
            self.spd = max(self.spd - 1, 0)
        elif cmd == 'TURN+':
            # self.angle = getattr(self, 'angle', 0) + 5
            self.add_task(lambda: self.car_truningrate(1))
        elif cmd == 'TURN-':
            # self.angle = getattr(self, 'angle', 0) - 5
            self.add_task(lambda: self.car_truningrate(-1))
        elif cmd == 'ACC+':
            if self.acc == 0:
                print("The constant speed startup mode has changed to the accelerated startup mode.")
            self.acc = min(self.acc + 5, 255)
            print(f"Now the accelerate is {self.acc}")
        elif cmd == 'ACC-':
            self.acc = max(self.acc - 5, 0)
            print(f"Now the accelerate is {self.acc}")
            if self.acc == 0:
                print("The accelerated startup mode has changed to the constant speed startup mode.")
        else:
            print(f"[警告] 未识别的 car_params_set 指令：{cmd}")


