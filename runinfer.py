#!/usr/bin/env python3
"""
Script to run the lipsync pipeline with different inference steps (3-20)
and save outputs with inference step numbers in the filename.
"""

import os
import yaml
import time
import shutil
from pathlib import Path
from main import App
from projectmanager import ProjectManager


def update_config_inference_steps(config_path, new_inference_steps):
    """Update the inference_steps in the YAML config file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    config['run']['inference_steps'] = new_inference_steps
    
    with open(config_path, 'w') as file:
        yaml.dump(config, file, default_flow_style=False, sort_keys=False)
    
    print(f"Updated config file with inference_steps: {new_inference_steps}")


def backup_and_restore_config(config_path):
    """Create a backup of the original config file."""
    backup_path = config_path.with_suffix('.yaml.backup')
    shutil.copy2(config_path, backup_path)
    return backup_path


def restore_config(config_path, backup_path):
    """Restore the original config file from backup."""
    shutil.copy2(backup_path, config_path)
    os.remove(backup_path)


def create_output_directory_with_steps(base_save_path, inference_steps):
    """Create output directory with inference steps in the name."""
    base_path = Path(base_save_path)
    parent_dir = base_path.parent
    base_name = base_path.name
    
    new_dir_name = f"{base_name}_steps_{inference_steps}"
    new_save_path = parent_dir / new_dir_name
    
    # Create directory if it doesn't exist
    new_save_path.mkdir(parents=True, exist_ok=True)
    
    return str(new_save_path)


def main():
    # Configuration
    base_dir = Path('.')
    models_dir = Path('../checkpoints/')
    config_file_path = base_dir / 'configs' / 'unet' / 'second_stage.yaml'
    
    # Test parameters - modify these as needed
    audio_path = "../test_data/audios/Perfect_2_5.wav"
    base_save_path = "../test_data/results/inference_steps_test"
    backgrounds = ['morning']  # You can add more: ['morning', 'night', 'noon', 'sunset']
    
    # Range of inference steps to test
    min_steps = 1
    max_steps = 17
    
    # Backup original config
    print("Creating backup of original config file...")
    backup_config_path = backup_and_restore_config(config_file_path)
    
    try:
        # Initialize project manager
        project_manager = ProjectManager(base_dir, models_dir)
        
        # Set common parameters
        project_manager.set_audio_path(audio_path)
        project_manager.set_background_paths(backgrounds)
        
        # Results summary
        results_summary = []
        
        print(f"\nStarting inference steps loop from {min_steps} to {max_steps}")
        print(f"Total runs: {max_steps - min_steps + 1}")
        print(f"Audio: {audio_path}")
        print(f"Backgrounds: {backgrounds}")
        print("=" * 80)
        
        # Track overall timing
        overall_start_time = time.time()
        cumulative_time = 0
        
        for current_run, inference_steps in enumerate(range(min_steps, max_steps + 1), 1):
            print(f"\n" + "="*50)
            print(f"RUN {current_run}/{max_steps - min_steps + 1}: inference_steps = {inference_steps}")
            print("="*50)
            
            try:
                # Update config file with new inference steps
                update_config_inference_steps(config_file_path, inference_steps)
                
                # Reinitialize the app to pick up new config settings
                lipsync_app = App(project_manager)
                
                # Create output directory with inference steps in name
                current_save_path = create_output_directory_with_steps(base_save_path, inference_steps)
                project_manager.set_save_path(current_save_path)
                
                print(f"Output directory: {current_save_path}")
                
                # Record start time
                start_time = time.time()
                print(f"Started at: {time.strftime('%H:%M:%S', time.localtime(start_time))}")
                
                # Run the lipsync application
                lipsync_app.run()
                
                # Record end time and calculate duration
                end_time = time.time()
                duration = end_time - start_time
                cumulative_time += duration
                
                # Calculate averages and estimates
                avg_time_per_run = cumulative_time / current_run
                remaining_runs = (max_steps - min_steps + 1) - current_run
                estimated_remaining_time = avg_time_per_run * remaining_runs
                
                # Log results
                result_info = {
                    'inference_steps': inference_steps,
                    'duration': duration,
                    'output_path': current_save_path,
                    'status': 'SUCCESS'
                }
                results_summary.append(result_info)
                
                print(f"Completed at: {time.strftime('%H:%M:%S', time.localtime(end_time))}")
                print(f"Run duration: {duration:.1f} seconds ({duration/60:.1f} minutes)")
                print(f"Cumulative time: {cumulative_time:.1f} seconds ({cumulative_time/60:.1f} minutes)")
                print(f"Average per run: {avg_time_per_run:.1f} seconds")
                print(f"Estimated remaining: {estimated_remaining_time:.1f} seconds ({estimated_remaining_time/60:.1f} minutes)")
                if remaining_runs > 0:
                    estimated_completion = time.time() + estimated_remaining_time
                    print(f"Estimated completion: {time.strftime('%H:%M:%S', time.localtime(estimated_completion))}")
                
            except Exception as e:
                error_info = {
                    'inference_steps': inference_steps,
                    'duration': 0,
                    'output_path': 'N/A',
                    'status': f'ERROR: {str(e)}'
                }
                results_summary.append(error_info)
                
                print(f"ERROR: {str(e)}")
                print(f"Cumulative time so far: {cumulative_time:.1f} seconds ({cumulative_time/60:.1f} minutes)")
                continue
        
        # Calculate total execution time
        overall_end_time = time.time()
        total_execution_time = overall_end_time - overall_start_time
        
        # Print final summary
        print("\n" + "=" * 80)
        print("FINAL RESULTS SUMMARY")
        print("=" * 80)
        print(f"Start time: {time.strftime('%H:%M:%S', time.localtime(overall_start_time))}")
        print(f"End time: {time.strftime('%H:%M:%S', time.localtime(overall_end_time))}")
        print(f"Total execution time: {total_execution_time:.1f} seconds ({total_execution_time/60:.1f} minutes)")
        print("-" * 80)
        
        successful_runs = 0
        failed_runs = 0
        total_duration = 0
        
        for result in results_summary:
            status_emoji = "✅" if result['status'] == 'SUCCESS' else "❌"
            if result['status'] == 'SUCCESS':
                print(f"{status_emoji} Steps: {result['inference_steps']:2d} | "
                      f"Time: {result['duration']:6.1f}s ({result['duration']/60:4.1f}min) | "
                      f"Status: {result['status']}")
                successful_runs += 1
                total_duration += result['duration']
            else:
                print(f"{status_emoji} Steps: {result['inference_steps']:2d} | "
                      f"Time: {'N/A':>6s} | "
                      f"Status: {result['status']}")
                failed_runs += 1
        
        print("-" * 80)
        print(f"✅ Successful runs: {successful_runs}")
        print(f"❌ Failed runs: {failed_runs}")
        print(f"⏱️  Total time: {total_duration:.2f} seconds")
        print(f"⏱️  Average time per successful run: {total_duration/successful_runs:.2f} seconds" if successful_runs > 0 else "")
        
        # Save results to file with detailed timing
        results_file = Path(base_save_path) / "inference_steps_results.txt"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(results_file, 'w') as f:
            f.write("Inference Steps Test Results\n")
            f.write("=" * 50 + "\n")
            f.write(f"Test started: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_start_time))}\n")
            f.write(f"Test ended: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_end_time))}\n")
            f.write(f"Total execution time: {total_execution_time:.1f} seconds ({total_execution_time/60:.1f} minutes)\n")
            f.write(f"Audio file: {audio_path}\n")
            f.write(f"Backgrounds: {backgrounds}\n")
            f.write(f"Steps range: {min_steps} to {max_steps}\n")
            f.write(f"Total runs: {len(results_summary)}\n")
            f.write(f"Successful: {successful_runs}\n")
            f.write(f"Failed: {failed_runs}\n")
            f.write(f"Total processing time: {total_duration:.1f} seconds ({total_duration/60:.1f} minutes)\n")
            if successful_runs > 0:
                f.write(f"Average time per successful run: {total_duration/successful_runs:.1f} seconds\n")
            f.write("\n")
            
            f.write("Detailed Results:\n")
            f.write("-" * 30 + "\n")
            for result in results_summary:
                f.write(f"Steps: {result['inference_steps']:2d} | ")
                if result['status'] == 'SUCCESS':
                    f.write(f"Time: {result['duration']:6.1f}s ({result['duration']/60:4.1f}min) | ")
                else:
                    f.write(f"Time: {'N/A':>6s} | ")
                f.write(f"Status: {result['status']}\n")
                if result['status'] == 'SUCCESS':
                    f.write(f"    Output: {result['output_path']}\n")
                f.write("\n")
        
        print(f"📝 Results saved to: {results_file}")
        
    finally:
        # Always restore the original config file
        print("\n🔧 Restoring original config file...")
        restore_config(config_file_path, backup_config_path)
        print("✅ Config file restored successfully")


if __name__ == "__main__":
    main()