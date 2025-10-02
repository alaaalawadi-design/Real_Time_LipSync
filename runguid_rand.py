#!/usr/bin/env python3
"""
Script to test different combinations of guidance scales and random seeds
for the lipsync pipeline.
"""

import os
import yaml
import time
import shutil
import itertools
from pathlib import Path
from main import App
from projectmanager import ProjectManager





def create_output_directory_with_params(base_save_path, guidance_scale, seed):
    """Create output directory with guidance scale and seed in the name."""
    base_path = Path(base_save_path)
    parent_dir = base_path.parent
    base_name = base_path.name
    
    new_dir_name = f"{base_name}_guidance_{guidance_scale}_seed_{seed}"
    new_save_path = parent_dir / new_dir_name
    
    new_save_path.mkdir(parents=True, exist_ok=True)
    return str(new_save_path)


def main():
    # Configuration
    base_dir = Path('.')
    models_dir = Path('../checkpoints/')
    
    # Test parameters
    audio_path = "../test_data/audios/Perfect_2_5.wav"
    base_save_path = "../test_data/results/guidance_seed_test"
    backgrounds = ['morning']  # You can add more backgrounds if needed
    
    # Parameter combinations to test
    guidance_scales = [0.5, 1.0, 1.5, 2.0]
    seeds = [1247, 42, 12345, 1337, 777, 888, 999, 42069]
    
    # Generate all combinations
    param_combinations = list(itertools.product(guidance_scales, seeds))
    total_runs = len(param_combinations)
    
    print(f"Testing {len(guidance_scales)} guidance scales with {len(seeds)} seeds")
    print(f"Guidance scales: {guidance_scales}")
    print(f"Seeds: {seeds}")
    print(f"Total combinations: {total_runs}")
    
    try:
        # Results summary
        results_summary = []
        overall_start_time = time.time()
        cumulative_time = 0
        
        print("\n" + "=" * 80)
        print("STARTING GUIDANCE SCALE & SEED COMBINATION TESTS")
        print("=" * 80)
        
        for run_index, (guidance_scale, seed) in enumerate(param_combinations, 1):
            print(f"\n" + "="*60)
            print(f"RUN {run_index}/{total_runs}")
            print(f"Guidance Scale: {guidance_scale} | Seed: {seed}")
            print("="*60)
            
            try:
                # Initialize project manager with specific parameters
                project_manager = ProjectManager(
                    base_dir=base_dir, 
                    models_dir=models_dir, 
                    seed=seed, 
                    guidance_scale=guidance_scale
                )
                
                # Set common parameters
                project_manager.set_audio_path(audio_path)
                project_manager.set_background_paths(backgrounds)
                
                # Create output directory with parameters in name
                current_save_path = create_output_directory_with_params(
                    base_save_path, guidance_scale, seed
                )
                project_manager.set_save_path(current_save_path)
                
                print(f"Output directory: {current_save_path}")
                
                # Initialize the app
                lipsync_app = App(project_manager)
                
                # Record start time
                start_time = time.time()
                print(f"Started at: {time.strftime('%H:%M:%S', time.localtime(start_time))}")
                
                # Run the lipsync application
                lipsync_app.run()
                
                # Record end time and calculate duration
                end_time = time.time()
                duration = end_time - start_time
                cumulative_time += duration
                
                # Calculate estimates
                avg_time_per_run = cumulative_time / run_index
                remaining_runs = total_runs - run_index
                estimated_remaining_time = avg_time_per_run * remaining_runs
                
                # Log results
                result_info = {
                    'guidance_scale': guidance_scale,
                    'seed': seed,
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
                
                # Check if output files were created
                output_video = Path(current_save_path) / "final_output.mp4"
                if output_video.exists():
                    file_size = output_video.stat().st_size / (1024 * 1024)  # MB
                    print(f"Output video: {file_size:.1f} MB")
                
            except Exception as e:
                error_info = {
                    'guidance_scale': guidance_scale,
                    'seed': seed,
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
        
        # Group results by guidance scale for analysis
        guidance_results = {}
        for result in results_summary:
            guidance_scale = result['guidance_scale']
            if guidance_scale not in guidance_results:
                guidance_results[guidance_scale] = {'success': 0, 'total_time': 0, 'results': []}
            
            guidance_results[guidance_scale]['results'].append(result)
            
            if result['status'] == 'SUCCESS':
                successful_runs += 1
                total_duration += result['duration']
                guidance_results[guidance_scale]['success'] += 1
                guidance_results[guidance_scale]['total_time'] += result['duration']
            else:
                failed_runs += 1
        
        # Print summary by guidance scale
        print("RESULTS BY GUIDANCE SCALE:")
        print("-" * 50)
        for guidance_scale in sorted(guidance_results.keys()):
            data = guidance_results[guidance_scale]
            success_rate = (data['success'] / len(data['results'])) * 100
            avg_time = data['total_time'] / data['success'] if data['success'] > 0 else 0
            print(f"Guidance {guidance_scale:3.1f}: {data['success']}/{len(data['results'])} successful "
                  f"({success_rate:.0f}%), avg time: {avg_time:.1f}s")
        
        print("-" * 80)
        print(f"Overall successful runs: {successful_runs}/{total_runs} ({successful_runs/total_runs*100:.0f}%)")
        print(f"Overall failed runs: {failed_runs}")
        print(f"Total processing time: {total_duration:.1f} seconds ({total_duration/60:.1f} minutes)")
        if successful_runs > 0:
            print(f"Average time per successful run: {total_duration/successful_runs:.1f} seconds")
        
        # Save detailed results to file
        results_file = Path(base_save_path) / "guidance_seed_results.txt"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(results_file, 'w') as f:
            f.write("Guidance Scale & Seed Combination Test Results\n")
            f.write("=" * 60 + "\n")
            f.write(f"Test started: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_start_time))}\n")
            f.write(f"Test ended: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_end_time))}\n")
            f.write(f"Total execution time: {total_execution_time:.1f} seconds ({total_execution_time/60:.1f} minutes)\n")
            f.write(f"Audio file: {audio_path}\n")
            f.write(f"Backgrounds: {backgrounds}\n")
            f.write(f"Guidance scales tested: {guidance_scales}\n")
            f.write(f"Seeds tested: {seeds}\n")
            f.write(f"Total combinations: {total_runs}\n")
            f.write(f"Successful: {successful_runs}\n")
            f.write(f"Failed: {failed_runs}\n")
            f.write(f"Total processing time: {total_duration:.1f} seconds ({total_duration/60:.1f} minutes)\n")
            if successful_runs > 0:
                f.write(f"Average time per successful run: {total_duration/successful_runs:.1f} seconds\n")
            f.write("\n")
            
            # Summary by guidance scale
            f.write("Results by Guidance Scale:\n")
            f.write("-" * 30 + "\n")
            for guidance_scale in sorted(guidance_results.keys()):
                data = guidance_results[guidance_scale]
                success_rate = (data['success'] / len(data['results'])) * 100
                avg_time = data['total_time'] / data['success'] if data['success'] > 0 else 0
                f.write(f"Guidance {guidance_scale:3.1f}: {data['success']}/{len(data['results'])} successful "
                       f"({success_rate:.0f}%), avg time: {avg_time:.1f}s\n")
            f.write("\n")
            
            # Detailed results
            f.write("Detailed Results:\n")
            f.write("-" * 40 + "\n")
            for result in results_summary:
                f.write(f"Guidance: {result['guidance_scale']:3.1f} | Seed: {result['seed']:5d} | ")
                if result['status'] == 'SUCCESS':
                    f.write(f"Time: {result['duration']:6.1f}s ({result['duration']/60:4.1f}min) | ")
                else:
                    f.write(f"Time: {'N/A':>6s} | ")
                f.write(f"Status: {result['status']}\n")
                if result['status'] == 'SUCCESS':
                    f.write(f"    Output: {result['output_path']}\n")
                f.write("\n")
        
        print("\nAnalysis complete - no config file backup/restore needed")
        print(f"Detailed results saved to: {results_file}")
        
        # Print recommendations
        print("\n" + "=" * 80)
        print("ANALYSIS & RECOMMENDATIONS")
        print("=" * 80)
        print("Compare the generated videos to evaluate:")
        print("- Quality differences between guidance scales")
        print("- Consistency across different random seeds")
        print("- Speed vs quality trade-offs")
        print("\nLower guidance scales (0.5) = Less guided, more diverse")
        print("Higher guidance scales (1.5-2.0) = More guided, more consistent")
    
    except KeyboardInterrupt:
        print("\n\nScript interrupted by user!")
        print(f"Completed {len(results_summary)} runs before interruption")
        if results_summary:
            successful = sum(1 for r in results_summary if r['status'] == 'SUCCESS')
            print(f"Successful runs: {successful}/{len(results_summary)}")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        print("Script terminated unexpectedly")
    finally:
        print("\nScript execution finished")


if __name__ == "__main__":
    main()