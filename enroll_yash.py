import os
from storage.db import Database
from core.security.vault import ProfileVault
from core.behavioral.models.profile import MindPrint

def force_enrollment():
    print("Initializing Database and Quantum Vault...")
    db = Database()
    vault = ProfileVault()
    
    # Using Beta to guarantee a 100% clean slate
    user_id = "Yash@Beta"
    
    print(f"Generating Post-Quantum Keys for {user_id}...")
    keys = vault.generate_user_keys()
    
    # 1. Inject the user into the registry
    success = db.create_user(
        user_id=user_id,
        kyber_public=keys["kyber_public"],
        kyber_secret=keys["kyber_secret"],
        dilithium_public=keys["dilithium_public"],
        dilithium_secret=keys["dilithium_secret"]
    )
    
    if success:
        print(f"Creating pristine blank ML profile for {user_id}...")
        # 2. Create the completely blank MindPrint profile
        blank_profile = MindPrint(user_id)
        
        # 3. Cryptographically seal the blank profile
        sealed_blob = vault.seal(
            profile_data=blank_profile.to_dict(),
            kyber_public_key=keys["kyber_public"],
            dilithium_secret_key=keys["dilithium_secret"]
        )
        
        # 4. Save the sealed blob to the database
        db.save_profile(user_id=user_id, sealed_blob=sealed_blob, sample_count=0)
        
        print(f"\n✅ SUCCESS: {user_id} securely registered with a clean profile!")
        print("You can now start the daemon. Just type normally for a few minutes.")
    else:
        print(f"\n❌ ERROR: Could not register {user_id}. They might already exist.")

if __name__ == "__main__":
    force_enrollment()