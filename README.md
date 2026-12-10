# Microservizio: `mar-decision-engine`

**Cervello on-edge** del rover M.A.R.: fusione multi-sensore, world model, navigator settoriale e Safety FSM.  
Pubblica i comandi di moto su MQTT; **non** parla direttamente con Arduino (ci pensa `mar-serial-bridge`).

Specifica di sistema (payload, priorità FSM, timeout): [`../ARCHITECTURE.md`](../ARCHITECTURE.md) §7–§10 §13.

---

## Ruolo

1. Aggrega LiDAR, vision, ultrasuoni, hardware e IMU in uno **Snapshot** (`world_model.py`).
2. Classifica il rischio con **safety bands** condivise (**40 / 70 / 80 cm**) e stabilizzatore EMA/isteresi.
3. Esegue la **FSM** (`fsm.py`) e sceglie manovre via `navigator.py`.
4. Filtra l’assetto da `mar/imu/raw` (`imu_fusion.py`) e ripubblica `mar/imu/telemetry`.
5. Espone salute del loop su `mar/decision/health`.

Moduli presenti ma **non** importati da `main.py`: `attention_controller.py`, `imu_filter.py`.  
La saccade / Active Perception runtime è implementata **nella FSM** (`INSPECTING_OBJECT`), non in `AttentionController`.

---

## Stati FSM

| Stato | Significato | Comandi tipici |
| :--- | :--- | :--- |
| `IDLE` | Fermo / non autonomo | `CMD:STOP` |
| `PATROL_FORWARD` | Marcia autonoma | `CMD:FORWARD,{speed}` |
| `INSPECTING_OBJECT` | Saccade verso alert LiDAR laterale | `CMD:TURN_*` poi `CMD:STOP` (~1.2 s) |
| `AVOIDANCE` | Sterzata settore migliore | `CMD:TURN_L/R,{deg}` |
| `ESCAPE` | Fronte bloccato / stuck | `CMD:BACKWARD,30` (max ~3 s) |
| `TERRAIN_HAZARD` | Ostacolo basso stereo | `CMD:STOP_TERRA` |
| `EMERGENCY_STOP` | Critico / tilt / TTC / E-STOP operatore | `CMD:STOP` |

### Priorità (ordine concettuale)

1. E-STOP operatore latched  
2. Tilt oltre soglia (default 40°)  
3. Non autonomo → IDLE  
4. Fronte affidabile &lt; 40 cm (e laterali molto vicini)  
5. TTC pericoloso (vz &lt; -25 cm/s, TTC &lt; 1.2 s, 2 tick)  
6. Risk CRITICAL  
7. Hold/exit da emergenza (eventuale escape)  
8. Ground hazard (`z_basso` &lt; 40 cm)  
9. Escape / avoidance in corso  
10. Stuck navigator  
11. HIGH / fronte &lt; 70 cm → avoidance o slow forward  
12. Alert LiDAR laterale + cooldown 6 s → inspecting  
13. Default patrol  

Parametri hold: E-STOP 1.5 s, avoidance 1.2 s, escape 1.5 s (max 3 s), terrain 1.5 s.  
Override manuale MQTT sopprime autonomia per `MAR_MANUAL_TIMEOUT_S` (default **3 s**).

---

## Safety bands

Fonte: `safety_bands.py` (condivisa concettualmente con vision/UI).

| Livello | Entra | Esce (isteresi) |
| :--- | ---: | ---: |
| CRITICAL | &lt; 40 cm | ≥ 52 cm |
| HIGH | &lt; 70 cm | ≥ 85 cm |
| MODERATE | &lt; 80 cm | ≥ 95 cm |
| LOW | ≥ 80 cm | — |

Risk model settoriale: pesi US 1.0, LiDAR 1.0, stereo 0.6 (stereo → 1.0 se `degraded`).  
Soglie risk value: CRITICAL ≥0.85, HIGH ≥0.60, MODERATE ≥0.30.

---

## Topic MQTT

### Subscribe

| Topic | Uso |
| :--- | :--- |
| `mar/lidar/alert`, `telemetry`, `scan` | Settori, alert, fronte |
| `mar/vision/detections`, `command`, `motion`, `ground_hazard` | Stereo / YOLO / hazard |
| `mar/ultrasonic/range`, `mar/hardware/telemetry`, `mar/hardware/status` | US + link motion |
| `mar/imu/raw` | Fusione assetto |
| `mar/slam/pose` | Stuck / navigazione |
| `mar/control/motion` | Rileva override manuale |
| `mar/safety/estop`, `mar/safety/resume` | Latch operatore |
| `mar/control/mode` | Sottoscritto; **nessun publisher in-tree** |

### Publish

| Topic | Contenuto |
| :--- | :--- |
| `mar/control/motion` | `{cmd, param, reason, state, source, timestamp}` |
| `mar/fsm/state` | Stato + fusion snapshot + navigation (@ `MAR_STATE_HZ`, default 10) |
| `mar/imu/telemetry` | roll/pitch/yaw filtrati |
| `mar/decision/health` | Sensori / stato / calib (~1 Hz) |

Forme JSON complete: [`../ARCHITECTURE.md` §7](../ARCHITECTURE.md).

---

## Variabili d’ambiente principali

| Env | Default | Note |
| :--- | :--- | :--- |
| `MQTT_BROKER` / `MQTT_PORT` | localhost / 1883 | |
| `MAR_DECISION_HZ` | 20 | Loop decisione |
| `MAR_STATE_HZ` | 10 | Pub `mar/fsm/state` |
| `MAR_CMD_REFRESH_S` | 0.5 | Re-publish comando attivo |
| `MAR_MANUAL_TIMEOUT_S` | 3.0 | Soppressione auto dopo teleop |
| `MAR_AUTONOMOUS` | 1 | |
| `MAR_FORWARD_SPEED` / `MAR_SLOW_SPEED` | 50 / 25 | |
| `IMU_CALIBRATION_SAMPLES` | 100 | |
| `IMU_CALIBRATION_TIMEOUT_S` | 12 | |
| `MAR_RISK_EMA_ALPHA` | 0.30 (FSM) | Stabilizzatore |

---

## Struttura

```text
mar-decision-engine/
├── main.py
├── world_model.py
├── fsm.py
├── navigator.py
├── safety_bands.py
├── risk_model.py
├── imu_fusion.py
├── attention_controller.py   # non cablato
├── imu_filter.py             # non cablato
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Avvio

```bash
pip install -r requirements.txt
MQTT_BROKER=localhost python main.py
```

Dipende dal broker e dai publisher sensori. Senza dati freschi la FSM resta in stati sicuri / idle; senza `motion_connected` non spinge manovre aggressive.

### Verifica

```bash
mosquitto_sub -h localhost -t 'mar/fsm/state' -v
mosquitto_sub -h localhost -t 'mar/control/motion' -v
```
