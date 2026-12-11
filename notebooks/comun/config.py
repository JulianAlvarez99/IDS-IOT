"""
Constantes compartidas por todos los notebooks.

Cualquier valor que más de un notebook necesite conocer vive aquí, para que un
cambio se haga una sola vez.
"""
from __future__ import annotations

# Semilla única del proyecto. Se usa en particiones, muestreos e inicialización de pesos.
SEED: int = 42

# Columna de etiquetas del dataset CIC-IoT-2023 (multiclase, 34 valores)
LABEL_COL: str = "label"

# Nombre de la clase de tráfico benigno; el resto de las clases son ataques
CLASE_BENIGNA: str = "BenignTraffic"

# Familia de cada una de las 34 clases, según la taxonomía de Neto et al. (2023).
# Se escribe explícitamente (no se deduce del prefijo) porque varias clases no
# siguen la convención "Familia-Ataque": VulnerabilityScan es Recon,
# DNS_Spoofing y MITM-ArpSpoofing son Spoofing, etc.
FAMILIA_DE_CLASE: dict[str, str] = {
    "BenignTraffic": "Benign",
    # DDoS (12)
    "DDoS-ICMP_Flood": "DDoS",
    "DDoS-UDP_Flood": "DDoS",
    "DDoS-TCP_Flood": "DDoS",
    "DDoS-PSHACK_Flood": "DDoS",
    "DDoS-SYN_Flood": "DDoS",
    "DDoS-RSTFINFlood": "DDoS",
    "DDoS-SynonymousIP_Flood": "DDoS",
    "DDoS-ICMP_Fragmentation": "DDoS",
    "DDoS-UDP_Fragmentation": "DDoS",
    "DDoS-ACK_Fragmentation": "DDoS",
    "DDoS-HTTP_Flood": "DDoS",
    "DDoS-SlowLoris": "DDoS",
    # DoS (4)
    "DoS-UDP_Flood": "DoS",
    "DoS-TCP_Flood": "DoS",
    "DoS-SYN_Flood": "DoS",
    "DoS-HTTP_Flood": "DoS",
    # Mirai (3)
    "Mirai-greeth_flood": "Mirai",
    "Mirai-udpplain": "Mirai",
    "Mirai-greip_flood": "Mirai",
    # Recon (5)
    "Recon-HostDiscovery": "Recon",
    "Recon-OSScan": "Recon",
    "Recon-PortScan": "Recon",
    "Recon-PingSweep": "Recon",
    "VulnerabilityScan": "Recon",
    # Spoofing (2)
    "MITM-ArpSpoofing": "Spoofing",
    "DNS_Spoofing": "Spoofing",
    # Web (6)
    "BrowserHijacking": "Web",
    "CommandInjection": "Web",
    "SqlInjection": "Web",
    "XSS": "Web",
    "Backdoor_Malware": "Web",
    "Uploading_Attack": "Web",
    # BruteForce (1)
    "DictionaryBruteForce": "BruteForce",
}

# Orden de presentación de las familias en tablas y gráficos
FAMILIAS: list[str] = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]

# Qué mide cada una de las 46 features, traducido de la tabla «Extracted Features» del
# README del dataset (Neto et al., 2023). La columna `ts` (marca de tiempo) de esa tabla
# no está en los CSV publicados.
DESCRIPCION_FEATURE: dict[str, str] = {
    "flow_duration": "Duración del flujo al que pertenece el paquete",
    "header_length": "Longitud de la cabecera",
    "protocol_type": "Protocolo (IP, UDP, TCP, IGMP, ICMP o desconocido), codificado como entero",
    "duration": "Tiempo de vida del paquete (TTL)",
    "rate": "Tasa de transmisión de paquetes en el flujo",
    "srate": "Tasa de transmisión de paquetes salientes en el flujo",
    "drate": "Tasa de transmisión de paquetes entrantes en el flujo",
    "fin_flag_number": "Valor del flag FIN",
    "syn_flag_number": "Valor del flag SYN",
    "rst_flag_number": "Valor del flag RST",
    "psh_flag_number": "Valor del flag PSH",
    "ack_flag_number": "Valor del flag ACK",
    "ece_flag_number": "Valor del flag ECE",
    "cwr_flag_number": "Valor del flag CWR",
    "ack_count": "Número de paquetes con el flag ACK activo en el mismo flujo",
    "syn_count": "Número de paquetes con el flag SYN activo en el mismo flujo",
    "fin_count": "Número de paquetes con el flag FIN activo en el mismo flujo",
    "urg_count": "Número de paquetes con el flag URG activo en el mismo flujo",
    "rst_count": "Número de paquetes con el flag RST activo en el mismo flujo",
    "http": "Indica si el protocolo de aplicación es HTTP",
    "https": "Indica si el protocolo de aplicación es HTTPS",
    "dns": "Indica si el protocolo de aplicación es DNS",
    "telnet": "Indica si el protocolo de aplicación es Telnet",
    "smtp": "Indica si el protocolo de aplicación es SMTP",
    "ssh": "Indica si el protocolo de aplicación es SSH",
    "irc": "Indica si el protocolo de aplicación es IRC",
    "tcp": "Indica si el protocolo de transporte es TCP",
    "udp": "Indica si el protocolo de transporte es UDP",
    "dhcp": "Indica si el protocolo de aplicación es DHCP",
    "arp": "Indica si el protocolo de enlace es ARP",
    "icmp": "Indica si el protocolo de red es ICMP",
    "ipv": "Indica si el protocolo de red es IP",
    "llc": "Indica si el protocolo de enlace es LLC",
    "tot_sum": "Suma de las longitudes de los paquetes del flujo",
    "min": "Longitud mínima de paquete en el flujo",
    "max": "Longitud máxima de paquete en el flujo",
    "avg": "Longitud media de paquete en el flujo",
    "std": "Desviación estándar de la longitud de paquete en el flujo",
    "tot_size": "Longitud del paquete",
    "iat": "Diferencia de tiempo con el paquete anterior",
    "number": "Número de paquetes del flujo",
    "magnitue": "Raíz de (media de longitudes entrantes + media de longitudes salientes)",
    "radius": "Raíz de (varianza de longitudes entrantes + varianza de longitudes salientes)",
    "covariance": "Covarianza entre las longitudes de los paquetes entrantes y salientes",
    "variance": "Varianza de las longitudes entrantes / varianza de las longitudes salientes",
    "weight": "Número de paquetes entrantes × número de paquetes salientes",
}
