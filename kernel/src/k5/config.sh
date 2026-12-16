# config.sh - kernel build flags per model and GPU architecture. Sourced by build.sh (which uses PAPER_BASE).
#   paper_flags <arch> <model> -> kernel flags on stdout
PAPER_BASE="-DTRANSPOSED_EPI -DSCOUT_NOCOPY -DSWIZZLE -DNOPAD_N"
PAPER_LEGACY="-DLEGACY_BLOCK0 -DALLOC_UNUSED"
#   paper_defs <model> -> model size macros on stdout (fc1 M1, K1 = hidden, dim)
paper_defs(){
  case "$1" in
    mixerL|vitL) echo "-DMLP_CLASS=FusedMlpL -DMLP_DATA=\"vitL\" -DMLP_M1=4096 -DMLP_K1=1024 -DMLP_M2=1024 -DMLP_K2=4096" ;;
    mixerB)      echo "-DMLP_CLASS=FusedMlpL -DMLP_DATA=\"mixerB\" -DMLP_M1=3072 -DMLP_K1=768 -DMLP_M2=768 -DMLP_K2=3072" ;;
    resmlpB)     echo "-DMLP_CLASS=FusedMlpR -DMLP_DATA=\"resmlpB\" -DMLP_M1=3072 -DMLP_K1=768 -DMLP_M2=768 -DMLP_K2=3072" ;;
    deitS)       echo "-DMLP_CLASS=FusedMlpR -DMLP_DATA=\"deitS\" -DMLP_M1=1536 -DMLP_K1=384 -DMLP_M2=384 -DMLP_K2=1536" ;;
    *) echo "paper_defs: no entry for $1" >&2; return 1 ;;
  esac
}
#   frozen_flags <arch> <model> -> GeluAS + direct store, with the tile chosen per architecture and model
FROZEN_BASE="-DFC1_GELU_AS -DFC2_DIRECT"
frozen_flags(){
  local M256="-DST2=3 -DTB2_M=256 -DWP2_M=64 -DTB2_N=64 -DWP2_N=32" N64="-DTB1_N=64 -DWP1_N=32 -DTB2_N=64 -DWP2_N=32"
  case "$1:$2" in
    sm_87:mixerL|sm_87:vitL|sm_87:mixerB) echo "$PAPER_LEGACY $FROZEN_BASE -DH_TOKEN" ;;
    sm_87:resmlpB) echo "$FROZEN_BASE -DH_TOKEN -DTB2_M=256 -DTB2_N=128 -DWP2_N=64" ;;
    sm_87:deitS)   echo "$FROZEN_BASE -DH_TOKEN $N64" ;;
    sm_89:mixerL|sm_89:vitL|sm_89:mixerB) echo "$PAPER_LEGACY $FROZEN_BASE $M256" ;;
    sm_89:resmlpB) echo "$FROZEN_BASE $M256" ;;
    sm_89:deitS)   echo "$FROZEN_BASE -DH_TOKEN -DST2=3 -DTB2_M=64 -DWP2_M=32 $N64" ;;
    *) echo "frozen_flags: no entry for $1 $2" >&2; return 1 ;;
  esac
}
paper_flags(){
  case "$1:$2" in
    sm_89:mixerL) echo "-DST2=3 $PAPER_LEGACY" ;;                                                  # st3
    sm_89:vitL)   echo "-DST2=3 -DTB2_M=256 -DWP2_M=64 -DTB2_N=64 -DWP2_N=32 $PAPER_LEGACY" ;;     # st3m256n64
    sm_87:mixerL|sm_87:vitL) echo "$PAPER_LEGACY" ;;                                               # scout_sw
    sm_89:mixerB)  echo "-DTB2_N=64 $PAPER_LEGACY" ;;
    sm_87:mixerB)  echo "$PAPER_LEGACY" ;;
    sm_89:resmlpB) echo "-DST2=3 -DTB2_M=256 -DWP2_M=64 -DTB2_N=64 -DWP2_N=32" ;;
    sm_87:resmlpB) echo "-DST2=3 -DTB2_N=64 -DWP2_N=32" ;;
    sm_89:deitS)   echo "-DST2=3 -DTB1_N=64 -DWP1_N=32 -DTB2_M=64 -DWP2_M=32 -DTB2_N=64 -DWP2_N=32" ;;
    sm_87:deitS)   echo "-DST2=3 -DSWZ1=1 -DTB1_N=64 -DWP1_N=32 -DTB2_M=64 -DWP2_M=32 -DTB2_N=64 -DWP2_N=32" ;;
    *) echo "paper_flags: no entry for $1 $2" >&2; return 1 ;;
  esac
}
