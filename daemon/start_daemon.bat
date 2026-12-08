@echo off
cd /d "D:\EDI\Sem 4\mindprint_x"
call mp_env\Scripts\activate
python daemon/service.py --user Yash@0911 --no-lock
pause