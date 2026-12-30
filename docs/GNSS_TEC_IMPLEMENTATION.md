# GNSS-TEC Real-Time Ingestion Implementation

## Overview

Real-time GPS TEC (Total Electron Content) for the AutoNVIS ionospheric monitoring system. The ingestion service connects to an NTRIP stream, processes RTCM3 messages, calculates calibrated slant TEC, and publishes it to RabbitMQ. The assimilation service takes it from there into a regional SR-UKF filter.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    NTRIP Stream (IGS)                       │
│              www.igs-ip.net:2101/RTCM3                      │
└───────────────────────┬─────────────────────────────────────┘
                        │ RTCM3 Binary Stream
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                   NTRIP Client                              │
│  - HTTP connection with authentication                      │
│  - Continuous binary stream reader                          │
│  - Automatic reconnection                                   │
└───────────────────────┬─────────────────────────────────────┘
                        │ Binary Chunks
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                   RTCM3 Parser                              │
│  - Message framing (preamble, length, CRC24Q)               │
│  - Types 1004, 1074-1077: GPS L1/L2 observables             │
│  - Type 1019: GPS ephemeris                                 │
│  - Types 1005, 1006: Station position (ARP)                 │
└───────────────────────┬─────────────────────────────────────┘
                        │ Parsed Observables
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                   TEC Calculator                            │
│  - Dual-frequency ionospheric delay, carrier-leveled        │
│  - Satellite and receiver bias removed                      │
│  - Geometry computation (azimuth, elevation)                │
│  - Quality control (elevation mask, SNR threshold)          │
│  - Error estimation                                         │
└───────────────────────┬─────────────────────────────────────┘
                        │ TEC Measurements
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                 Data Validation                             │
│  - TEC range check (0-300 TECU)                             │
│  - Elevation angle (>10°)                                   │
│  - Geographic coordinates                                   │
└───────────────────────┬─────────────────────────────────────┘
                        │ Validated TEC
                        ▼
┌─────────────────────────────────────────────────────────────┐
│              RabbitMQ Message Queue                         │
│           Topic: obs.gnss_tec                               │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│          Assimilation Service (15-min cycles)               │
│  - Collect TEC observations                                 │
│  - Update the regional SR-UKF, publish proc.grid_ready      │
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. NTRIP Client (`src/ingestion/gnss/ntrip_client.py`)

**Purpose**: Connect to NTRIP casters and receive RTCM3 data streams.

**Features**:
- HTTP/1.1 connection with NTRIP protocol headers
- HTTP Basic Authentication support
- Continuous binary stream reading
- Automatic reconnection with exponential backoff
- Async/await architecture for non-blocking I/O

**Key Methods**:
```python
async def connect() -> bool
async def read_data(chunk_size: int) -> Optional[bytes]
async def read_stream(callback: Callable, chunk_size: int)
async def disconnect()
```

### 2. RTCM3 Parser (`src/ingestion/gnss/rtcm3_parser.py`)

**Purpose**: Parse binary RTCM3 messages to extract GNSS observables.

**Features**:
- CRC24Q checksum verification
- Message framing and preamble detection
- Support for key message types:
  - Types 1004 and 1074 to 1077 (MSM4 to MSM7): GPS L1/L2 observables
  - Type 1019: GPS ephemeris
  - Types 1005 and 1006: Station antenna reference point (ARP)
- GLONASS messages are recognized but not decoded

**Key Methods**:
```python
def add_data(data: bytes) -> List[Dict[str, Any]]
def _extract_frame() -> Optional[bytes]
def _verify_crc(frame: bytes) -> bool
```

### 3. TEC Calculator (`src/ingestion/gnss/tec_calculator.py`)

**Purpose**: Calculate TEC from dual-frequency GNSS observables.

**Physics**:
The ionosphere is a dispersive medium where delay depends on frequency:
```
TEC = (f₁² × f₂²) / (40.3 × (f₁² - f₂²)) × (P₂ - P₁)
```

where:
- P₁, P₂ = pseudorange measurements (meters)
- f₁, f₂ = GPS L1, L2 frequencies (1575.42 MHz, 1227.60 MHz)
- TEC = Total Electron Content (TECU, 1 TECU = 10¹⁶ electrons/m²)

**Features**:
- Dual-frequency TEC calculation (pseudorange and carrier phase)
- Coordinate transformations (ECEF ↔ Geodetic WGS84)
- Azimuth and elevation computation
- Quality control:
  - Elevation mask: >10° (avoid multipath)
  - TEC range: 0-300 TECU
  - SNR threshold: >20 dB-Hz
- Error propagation and estimation

**Key Methods**:
```python
def calculate_tec_from_pseudorange(p1, p2, f1, f2) -> float
def calculate_azimuth_elevation(...) -> Tuple[float, float]
def ecef_to_geodetic(x, y, z) -> Tuple[float, float, float]
def validate_measurement(tec, elevation, snr) -> Tuple[bool, str]
```

### 4. GNSS-TEC Client (`src/ingestion/gnss/gnss_tec_client.py`)

**Purpose**: High-level orchestration of GNSS-TEC data pipeline.

**Features**:
- Integrates NTRIP client, RTCM3 parser, and TEC calculator
- Data validation using existing `DataValidator`
- Message queue publishing to `obs.gnss_tec` topic
- Statistics tracking
- Async monitoring loop

**Key Methods**:
```python
def process_rtcm_data(data: bytes)
def publish_tec_measurement(measurement: Dict)
async def run_monitoring_loop()
```

## Configuration

### Production Config (`config/production.yml`)

```yaml
data_sources:
  # GNSS-TEC via IGS NTRIP
  ntrip_host: "www.igs-ip.net"
  ntrip_port: 2101
  ntrip_mountpoint: "RTCM3"
  ntrip_username: null  # Set via NTRIP_USER environment variable
  ntrip_password: null  # Set via NTRIP_PASS environment variable
```

### Environment Variables

For NTRIP authentication (if required by caster):
```bash
export NTRIP_USER="your_username"
export NTRIP_PASS="your_password"
```

## Message Format

TEC measurements published to `obs.gnss_tec` topic follow this schema:

```json
{
  "topic": "obs.gnss_tec",
  "timestamp": "2026-02-12T20:30:00Z",
  "source": "gnss_tec_client",
  "data": {
    "receiver_lat": 42.5,
    "receiver_lon": -71.5,
    "receiver_alt": 100.0,
    "satellite_lat": 45.0,
    "satellite_lon": -70.0,
    "satellite_alt": 20200000.0,
    "azimuth": 135.5,
    "elevation": 45.0,
    "tec_value": 25.5,
    "tec_error": 1.2,
    "receiver_bias": -7.0,
    "receiver_bias_error": 3.1,
    "station_id": "STATION:0",
    "timestamp": "2026-02-12T20:30:00Z",
    "satellite_id": 12,
    "gnss_type": "GPS"
  }
}
```

- `tec_value` is slant TEC in TECU with satellite and receiver bias already removed.
- `tec_error` (1 sigma) is independent between satellites.
- `receiver_bias_error` (1 sigma) is shared by all measurements of the station. `receiver_bias` is what was subtracted.

## Integration with Filter

The `TECObservationModel` in `src/assimilation/include/observation_model.hpp` already supports TEC measurements:

```cpp
struct TECMeasurement {
    double latitude;       // Receiver latitude (deg)
    double longitude;      // Receiver longitude (deg)
    double altitude;       // Receiver altitude (km)
    double sat_latitude;   // Satellite latitude (deg)
    double sat_longitude;  // Satellite longitude (deg)
    double sat_altitude;   // Satellite altitude (km)
    double azimuth;        // Azimuth angle (deg)
    double elevation;      // Elevation angle (deg)
    double tec_value;      // Measured TEC (TECU)
    double tec_error;      // TEC measurement error (TECU)
};
```

The assimilation service (`src/assimilation/service.py`):
1. Checks each message and keeps the newest per receiver-satellite path
2. When the supervisor triggers a cycle, drops stale values, paths outside the region and outliers
3. Subtracts the plasmasphere allowance and builds the error covariance, with receiver bias and plasmasphere errors shared between paths
4. Updates the SR-UKF, which integrates the electron density along the straight receiver-satellite line
5. Publishes the grid, its uncertainty and the number of observations used on `proc.grid_ready`

## Usage

### Standalone Execution

Run GNSS-TEC client independently:
```bash
python3 -m src.ingestion.gnss.gnss_tec_client
```

### As Part of Ingestion Service

The client is integrated into `src/ingestion/main.py`:
```bash
python3 -m src.ingestion.main
```

This starts all ingestion services:
- GOES X-ray monitoring
- ACE solar wind monitoring
- **GNSS-TEC monitoring**

### Testing

Run unit tests:
```bash
# Install dependencies first
pip install -r requirements.txt

# Run tests
pytest tests/unit/test_gnss_tec.py -v
```

Test coverage includes:
- NTRIP client connection and authentication
- RTCM3 message parsing and CRC verification
- TEC calculation algorithms
- Coordinate transformations
- Quality control validation
- Client integration

## Dependencies

All required packages are in `requirements.txt`:
- `numpy>=1.24.0` - TEC calculations and coordinate transformations
- `aiohttp>=3.8.0` - Async HTTP for NTRIP client
- `pika>=1.3.0` - RabbitMQ message queue
- `pytest>=7.3.0`, `pytest-asyncio>=0.21.0` - Testing

## Performance Characteristics

### Data Rates
- **NTRIP stream bandwidth**: ~1-5 kB/s (depends on station count)
- **RTCM3 message rate**: ~1-10 Hz (varies by caster)
- **TEC measurements**: 2 per minute for each satellite in use
- **Network latency**: 50-500 ms (depends on caster location)

### Resource Usage
- **Memory**: ~50 MB (parser buffers, calculation arrays)
- **CPU**: <5% (single core, async I/O)
- **Network**: ~10-50 kB/s (NTRIP stream + message queue)

### Quality Control
- **Elevation mask**: 10° (reduces multipath errors)
- **TEC range**: 0-300 TECU (sanity check)
- **SNR threshold**: 20 dB-Hz (signal quality)
- **Accuracy**: one recorded station-day (AL50, December 28, 2026) agreed with an independent calculation to 0.8 TECU RMS in vertical TEC. The receiver bias stays uncertain by about 2.5 TECU

## Known Limitations and Future Work

### Current Limitations

1. **GPS Only**
   - GLONASS, Galileo and BeiDou observations are ignored

2. **Single Station**
   - Configured for a single NTRIP mountpoint
   - The assimilation service accepts several stations; the ingestion service reads one

3. **Receiver Calibration Is Not Saved**
   - After a restart it takes about an hour before TEC is published again

### Future Enhancements

1. **Multi-Station Support**
   - Connect to multiple NTRIP mountpoints
   - Aggregate TEC from regional networks (CORS, IGS)

2. **Real-Time Quality Metrics**
   - Compute multipath indicators
   - Track lock time and phase continuity
   - Generate quality flags for filter weighting

3. **Integration with Ionosonde**
   - Combine TEC with ionosonde hmF2/foF2 measurements
   - Improve vertical electron density profile estimation

## Troubleshooting

### Connection Issues

**Problem**: Cannot connect to NTRIP caster
```
NTRIP connection failed with status 401
```

**Solution**: Check authentication credentials
```bash
# Set environment variables
export NTRIP_USER="your_username"
export NTRIP_PASS="your_password"

# Or update config/production.yml
```

### Parser Errors

**Problem**: CRC check failures
```
RTCM3 CRC check failed
```

**Solution**: Network corruption or incompatible mountpoint
- Try different NTRIP mountpoint
- Check network quality
- Verify RTCM3 version compatibility

### No TEC Measurements

**Problem**: Receiving data but no TEC published

**Solution**: Read the once-a-minute status line in the ingestion log. It counts the satellites not used by reason, such as `receiver bias not settled` or `no usable ephemeris`

### Low Data Rate

**Problem**: Very few TEC measurements
```
tec_measurements_published: 5 (after 1 hour)
```

**Solution**: Quality control filtering
- Check elevation angles (many satellites below 10° mask)
- Verify receiver position is correct
- Lower quality thresholds for testing

## References

### RTCM Standards
- RTCM Standard 10403.3: RTCM 3.3 Differential GNSS Services

### IGS Resources
- IGS NTRIP Service: http://www.igs-ip.net/
- IGS Data Products: https://igs.org/products/

### TEC Calculation
- Hofmann-Wellenhof, B., et al. (2008). "GNSS – Global Navigation Satellite Systems"
- Komjathy, A. (1997). "Global Ionospheric Total Electron Content Mapping"

### Ionospheric Physics
- Kelley, M.C. (2009). "The Earth's Ionosphere: Plasma Physics and Electrodynamics"
- Davies, K. (1990). "Ionospheric Radio"

## Support

For issues or questions:
1. Check logs in `logs/ingestion/gnss_tec.log`
2. Review message queue status: `rabbitmqctl list_queues`
3. Monitor statistics: `client.statistics` property
4. Enable debug logging: Set `LOG_LEVEL=DEBUG` in environment

## License

Part of AutoNVIS system - MIT License
