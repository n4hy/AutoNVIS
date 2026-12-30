# GNSS-TEC Quick Start Guide

## Installation

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure NTRIP Access** (if authentication required)
   ```bash
   export NTRIP_USER="your_username"
   export NTRIP_PASS="your_password"
   ```

3. **Set the Station and the Site** in `config/production.yml`
   ```yaml
   propagation:
     tx_lat: 37.20    # the site, here Kentland Farm, Virginia (approximate)
     tx_lon: -80.58
   data_sources:
     ntrip_host: caster.example.org
     ntrip_port: 2101
     ntrip_mountpoint: STATION
   ```
   The station must send GPS L1 and L2 observations (RTCM 1004 or 1074 to 1077)
   and its position (1005 or 1006). If it sends no ephemerides (1019), set
   `ntrip_ephemeris_mountpoint` to a stream that does.

## Running GNSS-TEC Ingestion

### Option 1: Standalone GNSS-TEC Client

```bash
python3 -m src.ingestion.gnss.gnss_tec_client
```

### Option 2: Full Ingestion Service (Recommended)

```bash
python3 -m src.ingestion.main
```

This starts all data ingestion services:
- GOES X-ray monitoring
- ACE solar wind monitoring
- GNSS-TEC monitoring

## Testing

### Run Unit Tests

```bash
# Run all GNSS-TEC tests
pytest tests/unit/test_gnss_tec.py -v

# Run specific test
pytest tests/unit/test_gnss_tec.py::TestTECCalculator::test_calculate_tec_from_pseudorange -v

# Run with coverage
pytest tests/unit/test_gnss_tec.py --cov=src.ingestion.gnss --cov-report=html
```

### Test Individual Components

**Test NTRIP Connection:**
```python
import asyncio
from src.ingestion.gnss.ntrip_client import NTRIPClient

async def test():
    client = NTRIPClient(
        host="www.igs-ip.net",
        port=2101,
        mountpoint="RTCM3"
    )

    connected = await client.connect()
    print(f"Connected: {connected}")

    if connected:
        chunk = await client.read_data(1024)
        print(f"Read {len(chunk) if chunk else 0} bytes")
        await client.disconnect()

asyncio.run(test())
```

**Test TEC Calculation:**
```python
from src.ingestion.gnss.tec_calculator import TECCalculator, GPS_L1_FREQ, GPS_L2_FREQ

calculator = TECCalculator()

# Simulate measurements with ionospheric delay
p1 = 20000000.0  # L1 pseudorange (meters)
p2 = 20000100.0  # L2 pseudorange (100m more delay)

tec = calculator.calculate_tec_from_pseudorange(p1, p2, GPS_L1_FREQ, GPS_L2_FREQ)
print(f"TEC: {tec:.2f} TECU")
```

## Monitoring

### Check Service Status

```bash
# View logs
tail -f logs/ingestion/gnss_tec.log

# View all ingestion logs
tail -f logs/ingestion/orchestrator.log
```

### Monitor Message Queue

```bash
# List queues
sudo rabbitmqctl list_queues

# Monitor messages
sudo rabbitmqctl list_consumers

# Check obs.gnss_tec topic
sudo rabbitmqctl list_bindings | grep obs.gnss_tec
```

### View Statistics

The client provides real-time statistics accessible via the `statistics` property:

```python
from src.ingestion.gnss.gnss_tec_client import GNSSTECClient

client = GNSSTECClient()
stats = client.statistics

print(f"RTCM messages: {stats['rtcm_messages_processed']}")
print(f"TEC published: {stats['tec_measurements_published']}")
print(f"Parser stats: {stats['rtcm_parser']}")
print(f"Calculator stats: {stats['tec_calculator']}")
```

## Troubleshooting

### Connection Timeout

**Symptom:**
```
NTRIP connection timeout
```

**Solution:**
- Check network connectivity: `ping www.igs-ip.net`
- Verify port 2101 is not blocked by firewall
- Try different NTRIP mountpoint

### Authentication Failed

**Symptom:**
```
NTRIP authentication failed (401 Unauthorized)
```

**Solution:**
- Verify credentials in environment variables
- Check if mountpoint requires authentication
- Some public mountpoints don't need credentials (try setting to None)

### No Data Published

**Symptom:**
```
Connected to NTRIP stream but no TEC measurements published
```

**Solution:** the client logs once a minute what became of the satellites, for example
```
GNSS-TEC from STATION: 0 measurements published in the last minute; receiver bias -11.5 ± 17.1 TECU; not used: 344 receiver bias not settled, 60 low elevation
```
- `receiver bias not settled`: normal for about the first hour after a start
- `no usable ephemeris`: no RTCM 1019 yet, or the station does not send it
- `no station position yet`: the stream lacks RTCM 1005 and 1006
- `incomplete L1/L2 data`: the station does not track L2 on those satellites

### CRC Errors

**Symptom:**
```
RTCM3 CRC check failed
```

**Solution:**
- Network corruption - check connection quality
- Try different NTRIP mountpoint
- Verify RTCM3 version compatibility

## Next Steps

### Integration with Filter

Run the assimilation service and the supervisor next to the ingestion service:
```bash
python3 -m src.assimilation.service
python3 -m src.supervisor.main
```
Every cycle logs how many TEC observations it used. `curl http://localhost:50051/status` shows the last one.

### Without a Caster

Replay a recorded RINEX 2 file with its navigation file, for example from a NOAA CORS station:
```bash
python3 scripts/replay_gnss_tec.py observations.26o navigation.26n
```
Then set `ntrip_host: localhost`, `ntrip_port: 2101` and `ntrip_mountpoint: REPLAY`.

## File Locations

### Source Code
- `src/ingestion/gnss/ntrip_client.py` - NTRIP client
- `src/ingestion/gnss/rtcm3_parser.py` - RTCM3 parser
- `src/ingestion/gnss/tec_calculator.py` - TEC calculation
- `src/ingestion/gnss/gps_orbits.py` - Satellite positions
- `src/ingestion/gnss/carrier_leveling.py` - Carrier-phase smoothing
- `src/ingestion/gnss/receiver_bias.py` - Receiver calibration
- `src/ingestion/gnss/gnss_tec_client.py` - Main client
- `src/assimilation/service.py` - Assimilation service
- `src/ingestion/main.py` - Ingestion orchestrator

### Configuration
- `config/production.yml` - NTRIP settings

### Tests
- `tests/unit/test_gnss_tec.py`, `test_rtcm3_gps_decoding.py`, `test_gps_tec_calibration.py` - Ingestion
- `tests/unit/test_regional_tec_filter.py`, `test_assimilation_service.py` - Assimilation

### Documentation
- `docs/GNSS_TEC_IMPLEMENTATION.md` - Full implementation guide
- `GNSS_TEC_QUICKSTART.md` - This file

## Support

For detailed information, see `docs/GNSS_TEC_IMPLEMENTATION.md`.
