#!/usr/bin/env python3
"""
traffic_system_monolith.py
Full monolithic AI Traffic Congestion Control System merged with SUMO simulation.
Author: AI Traffic Systems (merged)
Date: Generated Dec 2025
"""

# Minimal WHY comments only where needed.

import os
import sys
import time
import json
import yaml
import cv2
import sqlite3
import shutil
import random
import threading
import subprocess
import warnings
from pathlib import Path
from datetime import datetime
from collections import deque, defaultdict
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings('ignore')

# -------------------------
# Auto-install Python deps
# -------------------------
def install_requirements():
    required = [
        "ultralytics", "opencv-python", "pyyaml", "flask", "flask-socketio",
        "albumentations", "pandas", "matplotlib", "seaborn", "tqdm",
        "traci", "sumolib", "torch"
    ]
    missing = []
    for pkg in required:
        try:
            __import__(pkg.split("-")[0])
        except Exception:
            missing.append(pkg)
    if missing:
        print(f"Installing missing packages: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)
        print("Installed Python packages.")
install_requirements()

# Post-install imports
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from ultralytics import YOLO
import albumentations as A
from flask import Flask, render_template_string, Response, jsonify
from flask_socketio import SocketIO

# -------------------------
# CONFIG
# -------------------------
class Config:
    BASE_DIR = Path('traffic_system_monolith')
    DATA_DIR = BASE_DIR / 'data'
    BATCH_DIR = DATA_DIR / 'batches'
    MODELS_DIR = BASE_DIR / 'models'
    LOGS_DIR = BASE_DIR / 'logs'
    DB_PATH = BASE_DIR / 'traffic.db'
    BATCH_SIZE = 100
    USE_THREADING = True
    MAX_WORKERS = 4
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.2
    TEST_SPLIT = 0.1
    MODEL_SIZE = 'yolov8n'
    IMG_SIZE = 640
    TRAIN_BATCH_SIZE = 8
    EPOCHS = 20
    CLASSES = {0:'car',1:'bus',2:'truck',3:'motorcycle',4:'auto_rickshaw',5:'bicycle',6:'person'}
    MIN_GREEN_TIME = 15
    MAX_GREEN_TIME = 90
    YELLOW_TIME = 3
    ALL_RED_TIME = 2
    CONGESTION_THRESHOLDS = {
        'clear': (0, 5), 'low': (5, 10), 'moderate': (10, 20),
        'high': (20, 35), 'critical': (35, float('inf'))
    }
    @classmethod
    def setup_directories(cls):
        dirs = [
            cls.DATA_DIR, cls.BATCH_DIR, cls.MODELS_DIR, cls.LOGS_DIR,
            cls.DATA_DIR / 'train/images', cls.DATA_DIR / 'train/labels',
            cls.DATA_DIR / 'val/images', cls.DATA_DIR / 'val/labels',
            cls.DATA_DIR / 'test/images', cls.DATA_DIR / 'test/labels',
            cls.BATCH_DIR / 'metadata'
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

# -------------------------
# Logger
# -------------------------
class Logger:
    def __init__(self, name='TrafficSystem'):
        self.name = name
        Config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.log_file = Config.LOGS_DIR / f'{name}_{datetime.now():%Y%m%d}.log'
    def _log(self, level, message):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f"[{ts}] [{level}] {message}"
        print(line)
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(line + '\n')
        except:
            pass
    def info(self,m): self._log('INFO',m)
    def success(self,m): self._log('SUCCESS',m)
    def warning(self,m): self._log('WARNING',m)
    def error(self,m): self._log('ERROR',m)

logger = Logger()

# -------------------------
# DatabaseManager
# -------------------------
class DatabaseManager:
    def __init__(self):
        self.db_path = Config.DB_PATH
        self.lock = threading.Lock()
        self.initialize()
    def initialize(self):
        Config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        c = conn.cursor()
        c.execute("""CREATE TABLE IF NOT EXISTS traffic_states (
            id INTEGER PRIMARY KEY, timestamp TEXT, direction TEXT,
            vehicle_count INTEGER, avg_speed REAL, congestion_level TEXT, data TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS ai_decisions (
            id INTEGER PRIMARY KEY, timestamp TEXT, direction TEXT,
            decision_type TEXT, green_time INTEGER, reasoning TEXT, confidence REAL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS batch_operations (
            id INTEGER PRIMARY KEY, batch_name TEXT, operation TEXT,
            status TEXT, timestamp TEXT, details TEXT)""")
        conn.commit(); conn.close()
        logger.success("Database initialized")
    def _get_connection(self): return sqlite3.connect(str(self.db_path), check_same_thread=False)
    def store_traffic_state(self, state):
        with self.lock:
            try:
                conn=self._get_connection(); c=conn.cursor()
                c.execute("""INSERT INTO traffic_states (timestamp,direction,vehicle_count,avg_speed,congestion_level,data)
                    VALUES (?,?,?,?,?,?)""", (datetime.now().isoformat(), state.get('direction','main'), state.get('vehicle_count',0),
                                              state.get('avg_speed',0.0), state.get('congestion_level','clear'), json.dumps(state)))
                conn.commit(); conn.close()
            except Exception as e:
                logger.error(f"DB store error: {e}")
    def store_decision(self, decision):
        with self.lock:
            try:
                conn=self._get_connection(); c=conn.cursor()
                c.execute("""INSERT INTO ai_decisions (timestamp,direction,decision_type,green_time,reasoning,confidence)
                    VALUES (?,?,?,?,?,?)""",(datetime.now().isoformat(), decision.get('direction','main'),
                                              decision.get('type','adaptive'), decision.get('green_time',30),
                                              decision.get('reasoning',''), decision.get('confidence',1.0)))
                conn.commit(); conn.close()
            except Exception as e:
                logger.error(f"DB decision error: {e}")
    def log_batch_operation(self,batch_name,operation,status,details=None):
        with self.lock:
            try:
                conn=self._get_connection(); c=conn.cursor()
                c.execute("""INSERT INTO batch_operations (batch_name,operation,status,timestamp,details) VALUES (?,?,?,?,?)""",
                          (batch_name,operation,status,datetime.now().isoformat(), json.dumps(details) if details else None))
                conn.commit(); conn.close()
            except Exception as e:
                logger.error(f"Batch log error: {e}")

# -------------------------
# SumoInterface (integrated)
# -------------------------
try:
    import traci
except Exception:
    traci = None

class SumoInterface:
    def __init__(self, config_path="simulation.sumocfg", sumo_binary="sumo-gui"):
        self.config_path = config_path
        self.sumo_binary = sumo_binary
        self.running = False
        self.lock = threading.Lock()
        self.connected = False
    def start(self):
        if self.running:
            return
        if traci is None:
            logger.error("TraCI module not available. Install 'traci' and ensure SUMO is installed.")
            return
        cmd = [self.sumo_binary, "-c", self.config_path, "--start"]
        # start SUMO subprocess then connect
        def worker():
            try:
                traci.start(cmd)
                self.connected = True
                logger.success("SUMO TraCI connected")
            except Exception as e:
                logger.error(f"SUMO start/connect error: {e}")
        t = threading.Thread(target=worker, daemon=True)
        t.start()
        # wait for connection creation
        timeout = 10; waited=0
        while not self.connected and waited < timeout:
            time.sleep(0.5); waited += 0.5
        self.running = True
    def stop(self):
        if not self.running: return
        try:
            traci.close(False)
            logger.success("SUMO closed")
        except Exception as e:
            logger.error(f"SUMO close error: {e}")
        self.running=False; self.connected=False
    def step(self):
        with self.lock:
            try:
                traci.simulationStep()
            except Exception:
                pass
    def get_detector_counts(self):
        try:
            return {
                "north": traci.inductionloop.getLastStepVehicleNumber("north_det"),
                "south": traci.inductionloop.getLastStepVehicleNumber("south_det"),
                "east":  traci.inductionloop.getLastStepVehicleNumber("east_det"),
                "west":  traci.inductionloop.getLastStepVehicleNumber("west_det"),
            }
        except Exception:
            return {"north":0,"south":0,"east":0,"west":0}
    def apply_ai_phase(self, ns_green: bool):
        phase = 0 if ns_green else 2
        try:
            with self.lock:
                traci.trafficlight.setPhase("J1", phase)
            return phase
        except Exception:
            return None

# -------------------------
# DatasetGenerator (same as original, compacted)
# -------------------------
class BatchManager:
    def __init__(self):
        self.batch_dir = Config.BATCH_DIR
        self.metadata_file = self.batch_dir / 'metadata' / 'batch_info.json'
        self.metadata = self.load_metadata()
    def load_metadata(self):
        if self.metadata_file.exists():
            with open(self.metadata_file,'r') as f: return json.load(f)
        return {'batches':{}, 'total_images':0, 'splits':{'train':0,'val':0,'test':0}}
    def save_metadata(self):
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.metadata_file,'w') as f: json.dump(self.metadata,f,indent=2)
    def create_batch(self, split, batch_id, images, labels):
        batch_name = f"{split}_batch_{batch_id:04d}"
        batch_path = self.batch_dir / split / batch_name
        batch_path.mkdir(parents=True, exist_ok=True)
        for idx,(img,lbl) in enumerate(zip(images,labels)):
            img_name = f"{batch_name}_{idx:04d}.jpg"
            lbl_name = f"{batch_name}_{idx:04d}.txt"
            cv2.imwrite(str(batch_path / img_name), img)
            with open(batch_path / lbl_name,'w') as f:
                for label in lbl:
                    f.write(f"{label['class']} {label['x']} {label['y']} {label['w']} {label['h']}\n")
        self.metadata['batches'][batch_name] = {'split':split,'batch_id':batch_id,'num_images':len(images),'path':str(batch_path)}
        self.metadata['total_images'] += len(images)
        self.metadata['splits'][split] += len(images)
        self.save_metadata(); return batch_name
    def export_to_yolo_format(self):
        for split in ['train','val','test']:
            batches = {k:v for k,v in self.metadata['batches'].items() if v['split']==split}
            if not batches: continue
            img_dir = Config.DATA_DIR / split / 'images'; lbl_dir = Config.DATA_DIR / split / 'labels'
            total=0
            for batch_name,binfo in batches.items():
                bp=Path(binfo['path'])
                for img_file in bp.glob('*.jpg'):
                    shutil.copy(str(img_file), str(img_dir / img_file.name)); total+=1
                for lbl_file in bp.glob('*.txt'):
                    shutil.copy(str(lbl_file), str(lbl_dir / lbl_file.name))
            logger.info(f"Exported {total} images for {split}")
        logger.success("Export complete")
    def get_statistics(self):
        return {'total_batches':len(self.metadata['batches']), 'total_images':self.metadata['total_images'], 'splits':self.metadata['splits']}

class DatasetGenerator:
    def __init__(self):
        self.batch_manager=BatchManager()
        self.db=DatabaseManager()
    def generate_traffic_image(self):
        img = np.zeros((720,1280,3),dtype=np.uint8)
        for y in range(200):
            intensity=int(120+(y/200)*80); img[y,:]=[intensity,intensity-10,intensity-25]
        img[200:,:]=[65,65,65]
        for y in range(240,720,40):
            for x in range(0,1280,80):
                cv2.rectangle(img,(x,y),(x+40,y+6),(220,220,220),-1)
        num_vehicles=random.randint(5,25)
        for _ in range(num_vehicles):
            x=random.randint(50,1180); y=random.randint(240,650)
            w=random.randint(60,140); h=random.randint(40,90)
            color=random.choice([(70,140,220),(220,70,70),(70,200,110),(200,200,70),(150,90,200),(80,80,80)])
            cv2.rectangle(img,(x,y),(x+w,y+h),color,-1)
            cv2.rectangle(img,(x,y),(x+w,y+h),(255,255,255),2)
            wy=y+int(h*0.2); wh=int(h*0.3); cv2.rectangle(img,(x+8,wy),(x+w-8,wy+wh),(100,150,200),-1)
            wheel_y=y+h-5; cv2.circle(img,(x+15,wheel_y),7,(40,40,40),-1); cv2.circle(img,(x+w-15,wheel_y),7,(40,40,40),-1)
        noise=(np.random.normal(0,8,img.shape)).astype(np.uint8)
        img=cv2.add(img,noise)
        return img
    def generate_labels(self):
        labels=[]
        num_objects=random.randint(5,20)
        for _ in range(num_objects):
            class_id=random.choice([0,0,0,1,2,3,4])
            x=random.uniform(0.1,0.9); y=random.uniform(0.4,0.9); w=random.uniform(0.05,0.15); h=random.uniform(0.04,0.12)
            labels.append({'class':class_id,'x':x,'y':y,'w':w,'h':h})
        return labels
    def generate_single_sample(self): return self.generate_traffic_image(), self.generate_labels()
    def create_dataset_in_batches(self, total_images=1000, batch_size=100):
        logger.info(f"Generating {total_images} images in batches of {batch_size}")
        num_batches=(total_images+batch_size-1)//batch_size
        splits=[]
        for i in range(total_images):
            r=random.random()
            if r<Config.TRAIN_SPLIT: splits.append('train')
            elif r<Config.TRAIN_SPLIT+Config.VAL_SPLIT: splits.append('val')
            else: splits.append('test')
        batch_counters={'train':0,'val':0,'test':0}
        for batch_idx in tqdm(range(num_batches),desc="Creating batches"):
            start=batch_idx*batch_size; end=min(start+batch_size,total_images); batch_splits=splits[start:end]
            split_groups=defaultdict(list)
            for idx,sp in enumerate(batch_splits): split_groups[sp].append(idx)
            for sp,indices in split_groups.items():
                images=[]; labels=[]
                if Config.USE_THREADING:
                    with ThreadPoolExecutor(max_workers=Config.MAX_WORKERS) as ex:
                        futures=[ex.submit(self.generate_single_sample) for _ in indices]
                        for fut in futures:
                            img,lbl=fut.result(); images.append(img); labels.append(lbl)
                else:
                    for _ in indices:
                        img,lbl=self.generate_single_sample(); images.append(img); labels.append(lbl)
                if images:
                    batch_name=self.batch_manager.create_batch(sp,batch_counters[sp],images,labels)
                    self.db.log_batch_operation(batch_name,'create','completed',{'num_images':len(images)})
                    batch_counters[sp]+=1
        stats=self.batch_manager.get_statistics()
        logger.success("Dataset creation complete")
        logger.info(f"Total images: {stats['total_images']}")
        return True
    def create_yaml_config(self):
        config={'path':str(Config.DATA_DIR.absolute()), 'train':'train/images','val':'val/images','test':'test/images','nc':len(Config.CLASSES),'names':list(Config.CLASSES.values())}
        yaml_path=Config.DATA_DIR/'dataset.yaml'
        with open(yaml_path,'w') as f: yaml.dump(config,f,default_flow_style=False)
        logger.success(f"Dataset config created: {yaml_path}"); return yaml_path

# -------------------------
# DataAugmenter
# -------------------------
class DataAugmenter:
    def __init__(self):
        self.batch_manager=BatchManager()
        self.db=DatabaseManager()
        self.augmentations=A.Compose([A.RandomFog(p=0.2),A.RandomRain(p=0.15),A.RandomBrightnessContrast(p=0.5),
                                     A.GaussNoise(p=0.3),A.GaussianBlur(p=0.2),A.HueSaturationValue(p=0.4)],
                                    bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    def augment_dataset(self,factor=2):
        logger.info(f"Augmenting dataset factor={factor}")
        batches={k:v for k,v in self.batch_manager.metadata['batches'].items() if v['split']=='train'}
        if not batches: logger.warning("No train batches"); return
        batch_counter=len(batches)
        for batch_name,binfo in tqdm(list(batches.items()),desc="Augmenting"):
            bp=Path(binfo['path']); images=[]
            for img_file in sorted(bp.glob('*.jpg')):
                img=cv2.imread(str(img_file)); lbl_file=img_file.with_suffix('.txt')
                if lbl_file.exists():
                    with open(lbl_file,'r') as f:
                        lbl=[]
                        for line in f:
                            parts=line.strip().split()
                            if len(parts)==5:
                                lbl.append({'class':int(parts[0]),'x':float(parts[1]),'y':float(parts[2]),'w':float(parts[3]),'h':float(parts[4])})
                        images.append((img,lbl))
            aug_images=[]; aug_labels=[]
            for img,lbl in images:
                for _ in range(factor-1):
                    try:
                        bboxes=[[l['x'],l['y'],l['w'],l['h']] for l in lbl]; class_labels=[l['class'] for l in lbl]
                        augmented=self.augmentations(image=cv2.cvtColor(img,cv2.COLOR_BGR2RGB), bboxes=bboxes, class_labels=class_labels)
                        aug_img=cv2.cvtColor(augmented['image'],cv2.COLOR_RGB2BGR)
                        aug_lbl=[{'class':cls,'x':bbox[0],'y':bbox[1],'w':bbox[2],'h':bbox[3]} for cls,bbox in zip(augmented['class_labels'], augmented['bboxes'])]
                        aug_images.append(aug_img); aug_labels.append(aug_lbl)
                    except Exception:
                        continue
            if aug_images:
                new_batch=self.batch_manager.create_batch('train',batch_counter,aug_images,aug_labels)
                self.db.log_batch_operation(new_batch,'augment','completed'); batch_counter+=1
        stats=self.batch_manager.get_statistics(); logger.success("Augmentation complete")

# -------------------------
# ModelTrainer
# -------------------------
class ModelTrainer:
    def __init__(self):
        self.model=None; self.db=DatabaseManager()
    def train(self, epochs=None):
        epochs = epochs or Config.EPOCHS
        yaml_path = Config.DATA_DIR / 'dataset.yaml'
        if not yaml_path.exists():
            logger.error("Dataset yaml missing"); return False
        train_images=list((Config.DATA_DIR/'train/images').glob('*.jpg'))
        if not train_images:
            logger.info("No training images; exporting batches"); DatasetGenerator().batch_manager.export_to_yolo_format(); DatasetGenerator().create_yaml_config()
            train_images=list((Config.DATA_DIR/'train/images').glob('*.jpg'))
            if not train_images: logger.error("No images after export"); return False
        logger.info(f"Training images: {len(train_images)}")
        self.model = YOLO(f'{Config.MODEL_SIZE}.pt')
        device='cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Training on {device}")
        try:
            results = self.model.train(data=str(yaml_path), epochs=epochs, imgsz=Config.IMG_SIZE,
                                       batch=Config.TRAIN_BATCH_SIZE, device=device, workers=4,
                                       project=str(Config.MODELS_DIR), name='exp', exist_ok=True, verbose=True)
            logger.success("Training complete")
            best_model = Path(results.save_dir)/'weights'/'best.pt'
            if best_model.exists(): shutil.copy(str(best_model), str(Config.MODELS_DIR/'best.pt'))
            return True
        except Exception as e:
            logger.error(f"Training failed: {e}"); return False

# -------------------------
# TrafficDetector (uses YOLO track)
# -------------------------
class TrafficDetector:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = Config.MODELS_DIR / 'best.pt'
            if not model_path.exists(): model_path = f'{Config.MODEL_SIZE}.pt'
        self.model = YOLO(str(model_path))
        self.vehicle_classes = {0:'car',1:'bus',2:'truck',3:'motorcycle',4:'auto_rickshaw',5:'bicycle',6:'person'}
        logger.info(f"Detector loaded: {model_path}")
    def detect(self, frame):
        results = self.model.track(frame, persist=True, verbose=False, conf=0.4, iou=0.5, tracker='bytetrack.yaml')
        vehicles=[]
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls=int(box.cls[0]); if_cls = self.vehicle_classes.get(cls,None)
                if if_cls:
                    x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                    track_id=int(box.id[0]) if box.id is not None else -1
                    vehicles.append({'bbox':[int(x1),int(y1),int(x2-x1),int(y2-y1)], 'class':if_cls, 'confidence':float(box.conf[0]), 'track_id':track_id, 'center':(int((x1+x2)/2),int((y1+y2)/2))})
        return vehicles
    def annotate_frame(self, frame, detections):
        annotated=frame.copy()
        for det in detections:
            x,y,w,h = det['bbox']; color=(46,204,113)
            cv2.rectangle(annotated,(x,y),(x+w,y+h),color,2)
            label=f"{det['class']} #{det['track_id']}"
            cv2.putText(annotated,label,(x+5,y+20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
        return annotated

# -------------------------
# TrafficAnalyzer (uses SUMO data)
# -------------------------
class TrafficAnalyzer:
    def __init__(self, sumo: SumoInterface = None):
        self.db=DatabaseManager(); self.history=deque(maxlen=300); self.sumo=sumo
    def analyze(self, detections):
        count = len(detections)
        self.history.append(count)
        vehicle_types=defaultdict(int)
        for det in detections: vehicle_types[det['class']]+=1
        congestion=self._classify_congestion(count)
        state={'vehicle_count':count,'vehicle_types':dict(vehicle_types),'congestion_level':congestion,'timestamp':datetime.now().isoformat()}
        if self.sumo:
            s = self.sumo.get_detector_counts()
            state['sumo_counts']=s; state['vehicle_count']=max(state['vehicle_count'], s.get('north',0)+s.get('south',0)+s.get('east',0)+s.get('west',0))
        self.db.store_traffic_state(state); return state
    def _classify_congestion(self,count):
        for k,(mn,mx) in Config.CONGESTION_THRESHOLDS.items():
            if mn <= count < mx: return k
        return 'critical'
    def calculate_green_time(self, state):
        count = state['vehicle_count']; congestion = state['congestion_level']
        if count == 0:
            green_time = Config.MIN_GREEN_TIME; reasoning = "No vehicles"
        elif congestion == 'critical':
            green_time = Config.MAX_GREEN_TIME; reasoning = f"Critical: {count} vehicles"
        else:
            green_time = int(Config.MIN_GREEN_TIME + count * 2.0)
            reasoning = f"{congestion.title()}: {count} vehicles"
        green_time = max(Config.MIN_GREEN_TIME, min(green_time, Config.MAX_GREEN_TIME))
        decision={'green_time':green_time,'reasoning':reasoning,'congestion':congestion,'vehicle_count':count}
        self.db.store_decision(decision); return decision

# -------------------------
# RealTimeMonitor (integrates camera + SUMO + AI control)
# -------------------------
class RealTimeMonitor:
    def __init__(self, video_source=0, sumo: SumoInterface = None, web_dashboard=False):
        self.video_source = video_source
        self.detector = TrafficDetector()
        self.sumo = sumo
        self.analyzer = TrafficAnalyzer(sumo=self.sumo)
        self.running = False
        self.current_frame = None
        self.current_state = {}
        self.fps = 0
        self.lock = threading.Lock()
        self.web_dashboard = web_dashboard
        self.controller_thread = None
    def start(self):
        self.running = True
        t = threading.Thread(target=self._monitor_loop, daemon=True); t.start()
        if self.sumo:
            self.sumo.start()
        logger.success("Monitoring started")
    def stop(self):
        self.running=False
        if self.sumo: self.sumo.stop()
    def _monitor_loop(self):
        cap = cv2.VideoCapture(self.video_source)
        if not cap.isOpened():
            logger.error(f"Cannot open video source: {self.video_source}"); return
        frame_count=0; start_time=time.time()
        while self.running:
            ret, frame = cap.read()
            if not ret:
                if isinstance(self.video_source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,0); continue
                break
            detections = self.detector.detect(frame)
            state = self.analyzer.analyze(detections)
            decision = self.analyzer.calculate_green_time(state)
            # Apply AI decision to SUMO (simple: compare NS vs EW counts)
            if self.sumo:
                s = self.sumo.get_detector_counts()
                ns_pressure = s.get('north',0) + s.get('south',0)
                ew_pressure = s.get('east',0) + s.get('west',0)
                ns_green = ns_pressure >= ew_pressure
                applied_phase = self.sumo.apply_ai_phase(ns_green)
                state['sumo_applied_phase'] = applied_phase
                state['sumo_counts'] = s
            annotated = self.detector.annotate_frame(frame, detections)
            self._add_overlay(annotated, state, decision)
            with self.lock:
                self.current_frame = annotated
                self.current_state = {**state, **decision}
            frame_count += 1
            if frame_count % 30 == 0:
                self.fps = 30 / (time.time()-start_time); start_time=time.time()
            time.sleep(0.02)
        cap.release()
    def _add_overlay(self, frame, state, decision):
        overlay = frame.copy()
        cv2.rectangle(overlay,(10,10),(420,200),(0,0,0),-1); cv2.addWeighted(overlay,0.6,frame,0.4,0,frame)
        y=40
        lines=[f"Vehicles: {state.get('vehicle_count',0)}", f"Congestion: {state.get('congestion_level','unknown').upper()}",
               f"Green Time: {decision.get('green_time','--')}s", f"FPS: {self.fps:.1f}"]
        for line in lines:
            cv2.putText(frame,line,(20,y),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2); y+=35
    def get_frame(self):
        with self.lock:
            return self.current_frame.copy() if self.current_frame is not None else None
    def get_state(self):
        with self.lock:
            return self.current_state.copy()

# -------------------------
# WebDashboard
# -------------------------
DASHBOARD_HTML = """<!DOCTYPE html><html><head><title>Traffic Control Dashboard</title>
<style>*{box-sizing:border-box}body{font-family:Arial;background:#1a1a2e;color:#eee;padding:20px}h1{color:#e94560;text-align:center}
.container{max-width:1400px;margin:0 auto;display:grid;grid-template-columns:1fr 350px;gap:20px}.panel{background:#16213e;padding:20px;border-radius:10px}
img{width:100%;border-radius:5px}.stat{background:#0f3460;padding:15px;margin:10px 0;border-radius:5px}.stat-value{font-size:2rem;color:#e94560;font-weight:bold}.stat-label{color:#aaa}
</style><script>
function update(){fetch('/api/status').then(r=>r.json()).then(d=>{document.getElementById('v').textContent=d.vehicle_count||0;document.getElementById('c').textContent=(d.congestion_level||'unknown').toUpperCase();document.getElementById('g').textContent=d.green_time||'--';});}
setInterval(update,2000); update();
</script></head><body><h1>🚦 AI Traffic Control System</h1><div class="container"><div class="panel"><h2>Live Feed</h2><img src="/video_feed"></div><div class="panel"><h2>Statistics</h2><div class="stat"><div class="stat-value" id="v">0</div><div class="stat-label">Vehicles</div></div><div class="stat"><div class="stat-value" id="c">CLEAR</div><div class="stat-label">Congestion</div></div><div class="stat"><div class="stat-value" id="g">--</div><div class="stat-label">Green Time (s)</div></div></div></div></body></html>"""

class WebDashboard:
    def __init__(self, monitor: RealTimeMonitor):
        self.monitor = monitor
        self.app = Flask(__name__)
        self.app.config['SECRET_KEY']=os.environ.get('FLASK_SECRET_KEY', os.urandom(24).hex())
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        self.setup_routes()
    def setup_routes(self):
        @self.app.route('/')
        def index(): return render_template_string(DASHBOARD_HTML)
        @self.app.route('/video_feed')
        def video_feed(): return Response(self._generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
        @self.app.route('/api/status')
        def status(): return jsonify(self.monitor.get_state())
    def _generate_frames(self):
        while True:
            frame = self.monitor.get_frame()
            if frame is not None:
                ret,jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY,85])
                if ret:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+jpeg.tobytes()+b'\r\n')
            time.sleep(0.033)
    def run(self, host='0.0.0.0', port=5000):
        logger.info(f"Dashboard: http://{host}:{port}"); self.socketio.run(self.app, host=host, port=port, debug=False, use_reloader=False)

# -------------------------
# TrafficControlSystem (orchestrator)
# -------------------------
class TrafficControlSystem:
    def __init__(self, sumo_cfg="simulation.sumocfg"):
        Config.setup_directories()
        self.db = DatabaseManager()
        self.batch_manager = BatchManager()
        self.sumo = SumoInterface(config_path=sumo_cfg)
        logger.success("Traffic Control System initialized")
    def setup_dataset(self, num_images=500, batch_size=100):
        gen=DatasetGenerator(); gen.create_dataset_in_batches(num_images,batch_size); gen.batch_manager.export_to_yolo_format(); gen.create_yaml_config()
    def augment_data(self,factor=2): DataAugmenter().augment_dataset(factor)
    def train_model(self, epochs=20): return ModelTrainer().train(epochs)
    def start_monitoring(self, video_source=0, web_dashboard=True):
        monitor = RealTimeMonitor(video_source, sumo=self.sumo, web_dashboard=web_dashboard)
        monitor.start()
        if web_dashboard:
            dashboard = WebDashboard(monitor); dashboard.run()
        else:
            try:
                while True:
                    state=monitor.get_state(); logger.info(f"Vehicles: {state.get('vehicle_count',0)} | Congestion: {state.get('congestion_level','unknown')}")
                    time.sleep(5)
            except KeyboardInterrupt:
                monitor.stop()
    def show_stats(self):
        stats=self.batch_manager.get_statistics(); logger.info(f"Total batches: {stats['total_batches']} Total images: {stats['total_images']}")
    def run_complete_pipeline(self, num_images=500, batch_size=100, epochs=20, video_source=0):
        self.setup_dataset(num_images,batch_size); self.augment_data(2); self.train_model(epochs); self.start_monitoring(video_source, web_dashboard=True)

# -------------------------
# CLI
# -------------------------
def main():
    import argparse
    parser=argparse.ArgumentParser(description='AI Traffic Control Monolith')
    parser.add_argument('--mode', choices=['setup','augment','train','monitor','stats','complete'], default='complete')
    parser.add_argument('--images', type=int, default=500); parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=20); parser.add_argument('--video', default=0)
    parser.add_argument('--no-dashboard', action='store_true')
    args=parser.parse_args()
    system=TrafficControlSystem()
    try:
        if args.mode=='setup': system.setup_dataset(args.images,args.batch_size)
        elif args.mode=='augment': system.augment_data(2)
        elif args.mode=='train': system.train_model(args.epochs)
        elif args.mode=='monitor': system.start_monitoring(args.video, not args.no_dashboard)
        elif args.mode=='stats': system.show_stats()
        elif args.mode=='complete': system.run_complete_pipeline(args.images,args.batch_size,args.epochs,args.video)
    except KeyboardInterrupt:
        logger.warning("Operation cancelled by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        import traceback; traceback.print_exc()

if __name__ == '__main__':
    print("""
    AI TRAFFIC CONGESTION CONTROL SYSTEM - MONOLITH
    Usage examples:
      python traffic_system_monolith.py --mode monitor --video traffic.mp4
      python traffic_system_monolith.py --mode setup --images 500
      python traffic_system_monolith.py --mode train --epochs 10
    """)
    main()