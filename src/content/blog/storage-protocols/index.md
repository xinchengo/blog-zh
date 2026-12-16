---
title: "外部存储协议"
description: "本文是我某天闲来无事因为研究 iSCSI 协议整理的笔记，不做深究，仅做参考。 What is external storage in the perspective of a computer OS? —A set of storag…"
publishDate: 2026-11-11
category: tech
tags:
  - "tech"
language: 'zh'
draft: false
---

本文是我某天闲来无事因为研究 iSCSI 协议整理的笔记，不做深究，仅做参考。

What is **external storage** in the *perspective of a computer OS*?

—A set of storage *commands* accessible via a specific interface, common commands are listed below:

| Family | Commands                      | Local transport |    Network Transport     |
| :----: | ----------------------------- | --------------- | :----------------------: |
|  ATA   | `READ DMA`, `WRITE DMA`, ...  | SATA            |            –             |
|  SCSI  | `INQUIRY`, `TEST UNIT`, ...   | SAS, USB/UAS    |   iSCSI, SRP/RDMA, ...   |
|  NVMe  | `Read`, `Write`, `Flush`, ... | NVMe/PCIe       | NVMe/TCP, NVMe/RDMA, ... |

ATA, SCSI are maintained by [INCITS](https://www.incits.org) Committee T13 and T10, while NVMe is published directly by [NVM Express, Inc.](https://nvmexpress.org).

## Storage command set

### ATA

ATA, Advanced Technology Attachment 高级技术附件

#### Register model

ATA uses a **task-file/register model**—whose essence is, prepare the appropriate registers (*task files*) before issuing the command through the *command register*.

 - In PATA (Parallel ATA), the registers are literally IO ports;
 - In SATA (Serialized ATA), the registers are *virtual* memory addresses (named *memory mapped IO*, MMIO) managed by AHCI host controller, which communicates with the actual device.

:::details{title="MMIO"}

The sense of *registers* here is analogous to keyboard registers of LC3 in *Introduction to Computing Systems*.

In Linux system, the addresses allocated to specific PCI device can be listed by `sudo cat /proc/iomem`, which require `CAP_SYS_ADMIN` privilege (listed in `capsh --print`). If `sudo` still fails to reveal the addresses, you may be inside of a container (query via `systemd-detect-virt --container`).

:::

Traditional ATA *Command Block* registers (there are also Control Block registers):

| Offset | Register (write) | Register (read) |
| ------ | ---------------- | --------------- |
| 0      | Data             | Data            |
| 1      | Features         | Error           |
| 2      | Sector Count     | Sector Count    |
| 3      | LBA Low          | LBA Low         |
| 4      | LBA Mid          | LBA Mid         |
| 5      | LBA High         | LBA High        |
| 6      | Device/Head      | Device/Head     |
| 7      | Command          | Status          |

#### Command process
1. The host fills in the ATA *task-file* fields (features, sector count, LBA,
   and device).
2. It issues a command opcode.
3. The device reports `BSY`, `DRQ`, `ERR`, and other status bits while data is
   transferred with PIO (Programmed Input/Output) or DMA (Direct Memory Access).
4. On failure, the error register and (for queued commands) the completion
   information identify what went wrong.

Examples of ATA commands:

| Command                   | Opcode      | Purpose                                                                                  |
| ------------------------- | ----------- | ---------------------------------------------------------------------------------------- |
| `IDENTIFY DEVICE`         | `0xEC`      | return a 512-byte data structure containing information about itself                     |
| `SET FEATURES`            | `0xEF`      | configure device capabilities                                                            |
| `READ/WRITE SECTORS EXT`  | `0x24/0x34` | read/write data using 48-bit LBA, transfer via PIO                                       |
| `READ/WRITE DMA EXT`      | `0x25/0x35` | read/write data using 48-bit LBA, transfer via DMA                                       |
| `READ/WRITE FPDMA QUEUED` | `0x60/0x61` | read/write data with native command queuing (device and decide its order, useful in HDD) |
| `FLUSH CACHE EXT`         | `0xEA`      | commit cached write to non-volatile storage                                              |
| `DATA SET MANAGEMENT`     | `0x06`      | tell device certain block is no longer needed (TRIM, useful for SSD)                     |
| `SMART` command family    | `0xB0`      | retrieve disk SMART information                                                          |
| `STANDBY`                 | `0xE2`      | enter standby mode                                                                       |


:::details{title="SMART"}

SMART (Self-Monitoring, Analysis and Reporting Technology)—collection of diagnostic features of disks.

In Linux, `smartctl -a` can retrieve smart information of specific drive.

:::

### SCSI

SCSI, Small Computer System Interface 小型计算机系统界面

SCSI was historically designed as a *general purpose* peripheral communication architecture (which is achieved by today's USB), its modern ecosystem primarily focus on *storage*.

SCSI is more high-level than ATA and are more widely seen:
- modern USB drives typically use USB attached SCSI (UASP), while older ones use BOT (Bulk-Only Transport) protocol which is also SCSI;
- iSCSI send SCSI commands through TCP;
- `virtio-scsi` is the standard solution for hard drive in KVM virtual machines.

#### CDB model
Unlike ATA, SCSI employs a **Command Describer Block** model, which is a byte sequence with opcode and command-specific fields (like CPU instruction set).

SCSI commands are issued between the computer and SCSI controllers, which itself contains several *Logical Units*.

SCSI commands are divided to *Primary* command (SPC) and *Device-specific* commands, which contain block device (SBC), sequential access device (SSC), etc.

SCSI primary commands, SPC:

| Command           | Opcode | Length | Propose                                 |
| ----------------- | ------ | ------ | --------------------------------------- |
| `TEST UNIT READY` | `0x00` | 6      | check if a logical unit is ready.       |
| `INQUIRY`         | `0x12` | 6      | discover device identity / capabilities |
| `MODE SENSE(6)`   | `0x1A` | 6      | retrieve device parameters              |
| `REPORT LUNS`     | `0xA0` | 12     | discover logical units of a device      |

SCSI block commands, SBC:

| Command                   | Opcode        | Length | Purpose                             |
| ------------------------- | ------------- | ------ | ----------------------------------- |
| `READ(10)`/`READ(16)`     | `0x28`/`0x88` | 10/16  | read logical blocks                 |
| `WRITE(10)` / `WRITE(16)` | `0x2A`/`0x8A` | 10/16  | write logical blocks                |
| `SYNCHRONIZE CACHE`       | `0x35`/`0x91` | 10/16  | similar to ATA `FLUSH`              |
| `UNMAP`                   | `0x42`        | 10     | similar to ATA `SET MANAGEMENT`     |
| `READ CAPACITY`           | `0x25`        | 10     | retrieve device's logical capacity  |

### NVMe
NVMe, Non-Volatile Memory express 非易失快速存储

Like SCSI, NVMe basic blocks are called *namespaces*.

#### Queue model

NVMe is specifically designed for SSD, which uses a **queue-based** model, the commands are placed in a **submission queue** while the results are placed in a **completion queue**.

Command lifecycle:
1. Host prepares a 64-byte submission queue entry (SQE);
2. Host rings the *doorbell*, notifying that a new entry has been made;
3. Controller posts the completion into completion queue;
4. Controller writes a 16-byte completion queue entry (CQE);
5. Host detects the completion through polling or interrupt, and advances the completion queue head doorbell.

The protocol is designed to be *asynchronous*, meaning that completion may not arrive in order, instead, each command is given a command identifier (CID).

#### Commands

NVMe commands are of fixed length (like RISC CPU instruction sets)

Submission Queue:

| \#DWORD | Meaning                         |
| ------- | ------------------------------- |
| 0       | Opcode, Flags, CID              |
| 1       | Namespace Identifier (NSID)     |
| 2-3     | Reserved                        |
| 4-5     | Metadata pointer (MPTR)         |
| 6-9     | Data pointer (DPTR): PRP or SGL |
| 10-15   | Command-specific parameters     |
Completion Queue:

| \#DWORD | Meaning                         |
| ------- | ------------------------------- |
| 0       | Command-specific result         |
| 1       | Reserved                        |
| 2       | SQ head pointer + SQ Identifier |
| 3       | Command Identifier + Statusx`   |

NVMe commands:
- *admin* commands: `Identify`, `Get Features`, `Create I/O Submission Queue`, `Abort`, `Format NVM`, etc;
- *IO* commands: `Read`, `Write`, `Flush`, `Dataset Management`, `Compare`, `Verify`, etc;

## Storage in Linux

In Linux:
- SCSI is the 1st-tier, `/dev/sdx` correspond to SCSI disk, SCSI CD-ROM, SCSI tape and SCSI generic drivers;
- ATA is supported by translating SCSI calls via `libata`, so they appear like `/dev/sda` as well;
- NVMe are introduced in Linux 3.3 as another native device and appears as `/dev/nvmeXnY` where `X` represent controller and `Y` represent namespace.

SCSI commands `sg3_utils`, ATA commands `hdparm`, NVMe commands `nvme-cli`.
### iSCSI Wireshark

We can create KVM virtual machines to experiment iSCSI.

First, create two iSCSI machines:

```bash
sudo virt-install --name iscsi-initiator \
	--memory 2048 --vcpus 2 \
	--disk path=/var/lib/libvirt/images/iscsi-initiator.qcow2,size=16,format=qcow2,bus=virtio \
	--cdrom /<path>/debian-live-13.7.0-amd64-standard.iso \
	--os-variant debian13 \
	--network network=default,model=virtio \
	--graphics vnc,listen=0.0.0.0,password=<your passwd>
	
# the same with iscsi-target
```

#### Configure target
```bash
# Target CLI manages the *target subsystem* of Linux (more commonly known as TCM/LIO)
sudo apt install targetcli-fb

# Create a disk img of 1G
sudo mkdir -p /var/tmp/iscsi-lab
sudo truncate -s 1G /var/tmp/iscsi-lab/disk.img

sudo targetcli
```

Then in the `targetcli` (see `man targetcli` for meaning):

```
/backstores/fileio create labdisk /var/tmp/iscsi-lab/disk.img 1G
/iscsi create iqn.2026-11.example.lab:target1
/iscsi/iqn.2026-11.example.lab:target1/tpg1/luns create /backstores/fileio/labdisk
```

:::details{title="提示"}

`backstore`s are different kinds of local storage resources used to "back" the SCSI devices, `fileio` uses a local file as backend.

The `iqn.2026-11.example.lab:target` is a *World Wide Name, WWN* qualifier of a iSCSI target, there are different types of world wide names, such as `iqn`, `naa`, `eui`, `ib`.

:::

Then configure access control, in the initiator, run:
```bash
cat /etc/iscsi/initiatorname.iscsi
# which would look like:
# InitiatorName=iqn.1993-08.org.debian:01:abcdef123456
```

Back on the target machine:

```
/iscsi/iqn.2026-11.example.lab:target1/tpg1/acls create iqn.1993-08.org.debian:01:abcdef123456
/iscsi/iqn.2026-11.example.lab:target1/tpg1/portals ls
# You should be able to see the portal
saveconfig
exit
```
#### Configure initiator

```bash
sudo apt install open-iscsi sg3-utils lsscsi
sudo systemctl enable --now iscsid

# Discover available targets
sudo iscsiadm -m discovery \
    -t sendtargets \
    -p 192.168.122.<?>
# should return something like
# 192.168.122.<?>:3260,1 iqn.2026-11.example.lab:target1

# login
sudo iscsiadm -m node \
    -T iqn.2026-11.example.lab:target1 \
    -p 192.168.122.<?>:3260 \
    --login
    
# check whether device appeared
lsblk
lsscsi -t -g
```

#### Experiment

```bash
lsblk
sudo sg_inq /dev/sg1 # perform SCSI inquiry
sudo dd if=/dev/sda of=/dev/null bs=1M count=16 # copy data
sudo fdisk /dev/sda
sudo mkfs.ext4 /dev/sda
sudo mkdir -p /mnt/test  
sudo mount /dev/sda /mnt/test
vi hello.c
```

![](/images/posts/image.png)
