# Project Title

Wearable device that translates ASL to English in real time.

## Team

| Name   | GitHub                                                 | Email                 |
| ------ | ------------------------------------------------------ | --------------------- |
| Name 1 | [@pringlessingles](https://github.com/pringlessingles) | newton.tran@sjsu.edu  |
| Name 2 | [@under-dogeey](https://github.com/under-dogeey)       | robert.trinh@sjsu.edu |
| Name 3 | [@ajimenez8203](https://github.com/ajimenez8203)       | aaron.jimenez@sjsu.edu|
| Name 4 | [@mkhantkk](https://github.com/mkhantkk)               | minkhant.koko@sjsu.edu|

**Advisor:** Kaikai Liu

---

## Problem Statement

About 1 million people in the US uses ASL as their main sign of communication, yet majority of the hearing people do not understand it. Human interpeters are often not available, therefore showing how much gap there is in communcation especially in medical emergency situations. 

## Solution

Our project is an _Offline_ ASL translation embedded in a pair of glasses. There is a camera that streams the visual through ESP32 to a Jetson Nano which runs a trained model to recongize the hand signs and compose a sentence using a local LLM. The translated sentence then goes to the wearer through text-to-speech audio with no internet required.

### Key Features

- Fully offline
- Wearable factor

---

## Demo

#### Trial 1 (with Raspberry pi): https://drive.google.com/file/d/1KT8tJLhU8_RAIu3LAAFUE22tZD822viF/view?usp=drive_link
#### Trial 2 (with Raspberry pi): https://drive.google.com/file/d/14Ed6Ce-xtvRCOp3gI132woxyjiATuiI4/view?usp=drive_link

#### First H264 browser stream with 25-27 FPS: https://drive.google.com/file/d/1kxpYcOKgZbU-y9zeQ-B9SgL2epeLz3yH/view?usp=drive_link

Proof of FPS:
<img width="1313" height="735" alt="image" src="https://github.com/user-attachments/assets/cf6f124d-2c44-4676-9cd0-f05a475fc0db" />


---

## Screenshots (to be added)

| Feature     | Screenshot                                   |
| ----------- | -------------------------------------------- |
| [Feature 1] | ![Screenshot](docs/screenshots/feature1.png) |
| [Feature 2] | ![Screenshot](docs/screenshots/feature2.png) |

---

## Tech Stack

| Category   | Technology                      | Justification
| ---------- | ----------                      | -------------
| Frontend   |  N/A                            | N/A
| Backend    |  Python server on Jetson Nano   | Capable of running AI recognition model
| Database   |  N/A                            | N/A
| Hardware   |  1. Waveshare ESP32-P4-WIFI6    | 1. H.264 encoding and wifi capabilities
|            |  2. Jetson Nano                 | 2. Price-to-performance is good         
| Deployment |  ESP-IDF, JetPack SDK           | Provides native CSI and H.264 driver support


---

## Getting Started

### Prerequisites
 - ESP-IDF v5.4+
 - Python 3.10
 - Jetson Nano (with JetPack SDK installed)
 - [ESP32-P4-WIFI6](https://www.waveshare.com/esp32-p4-wifi6.htm?srsltid=AU7gw4WeEIDN37uu-iCemN2JvYfyvlCfVwbwqA15301aoQGrSNJV_nOV) from Waveshare
 - OV5647 camera module

### Installation

- Install ESP-IDF v5.4 or newer:
  - Visit Espressif's website: https://docs.espressif.com/projects/idf-im-ui/en/latest/
  - Follow Espressif's install guide for your system

- Build and flash the ESP32-P4 firmware:

```bash
git clone https://github.com/SJSU-CMPE-195/group-project-team-narm.git
cd group-project-team-narm
cd esp32-p4
idf.py set-target esp32p4
idf.py menuconfig
idf.py build
idf.py -p <PORT> flash monitor
```

- Set up the Jetson (Newton):
  - See `jetson-code/README.md`
- Set up the ESP32-P4 camera sender:
  - See `esp32-p4/README.md`

### Running the POC
1. With the ESP32-P4-WIFI6 powered off, wire a normally open momentary switch
   between the header pin labeled `2` and `GND`, and connect the OV5647 via
   MIPI-CSI. Then power on the board.
2. Build and flash the firmware from `esp32-p4/`.
3. On the Jetson, start the hotspot `ASLHotspot` and run `jetson-code/main.py`
   with the trained model. The default receiver listens on TCP port 5000.
4. After the board joins Wi-Fi and prints `ready`, press the external button
   to send native 1920x1080 H.264 to `10.42.0.1:5000` through the ESP32-C6
   Wi-Fi coprocessor. Press it again to stop and close the connection.
   See the [streaming runbook](docs/esp32_jetson_streaming_runbook.md).

### What's Next
- Optimize latency for real-time performance
- Design and prototype the physical glasses form factor
- Expand supported ASL vocabulary


### Running Locally

```bash
# Development mode
[dev command]

# The app will be available at http://localhost:XXXX
```

### Running Tests

```bash
[test command]
```

---

## API Reference

<details>
<summary>Click to expand API endpoints</summary>

| Method | Endpoint            | Description         |
| ------ | ------------------- | ------------------- |
| GET    | `/api/resource`     | Get all resources   |
| GET    | `/api/resource/:id` | Get resource by ID  |
| POST   | `/api/resource`     | Create new resource |
| PUT    | `/api/resource/:id` | Update resource     |
| DELETE | `/api/resource/:id` | Delete resource     |

</details>

---

## Project Structure

```
.
├── [folder]/           # Description
├── src/                # Source code files
├── tests/              # Test files
├── docs/               # Documentation files
└── README.md
```

---

## Contributing

1. Create a feature branch (`git checkout -b feature/amazing-feature`)
2. Commit your changes (`git commit -m 'Add amazing feature'`)
3. Push to the branch (`git push origin feature/amazing-feature`)
4. Open a Pull Request

### Branch Naming

- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation updates
- `refactor/` - Code refactoring

### Commit Messages

Use clear, descriptive commit messages:

- `Add user authentication endpoint`
- `Fix database connection timeout issue`
- `Update README with setup instructions`

---

## Acknowledgments

- [Resource/Library/Person]
- [Resource/Library/Person]

---

## License

This project is licensed under the <FILL IN> License - see the [LICENSE](LICENSE) file for details.

---

_CMPE 195A/B - Senior Design Project | San Jose State University | Spring 2026_
