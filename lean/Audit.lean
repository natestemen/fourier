import Fourier
import Lean.Util.CollectAxioms

/-!
Audit all declarations in the imported Fourier modules, including private
helpers. Traverse dependencies once, using the same collector as #print axioms.
-/

open Lean

run_cmd do
  let env ← getEnv
  let mut roots := #[]
  let mut count := 0
  for name in env.header.moduleNames, data in env.header.moduleData do
    if (`Fourier).isPrefixOf name then
      count := count + 1
      roots := roots ++ data.constNames
  for name in #[``Fourier.Young.canonical_batched_qft, ``Fourier.batched_accuracy,
      ``Fourier.Young.representation, ``Fourier.Young.generator_braid,
      ``Fourier.Contents.dimension, ``Fourier.Contents.differential,
      ``Fourier.Young.parseval, ``Fourier.Young.inverse_formula,
      ``Fourier.Young.covariance, ``Fourier.Young.unitary_eq_target,
      ``Fourier.Young.recurrence, ``Fourier.Young.OneBox.rows,
      ``Fourier.Young.OneBox.erase, ``Fourier.Young.OneBox.erase_error,
      ``Fourier.Young.Prefix.amplitude, ``Fourier.Contents.Band.ofTranslate_range,
      ``Fourier.Contents.Band.extraction_inside,
      ``Fourier.Young.Grid.detour, ``Fourier.Young.Grid.cell_columns,
      ``Fourier.Young.Grid.window_cell, ``Fourier.Young.Grid.contentGrid_eq,
      ``Fourier.Young.Grid.sweepMatrix_adjoint, ``Fourier.Young.Grid.Column.turn_detour,
      ``Fourier.Young.Grid.Column.turn_columns, ``Fourier.Young.Grid.Column.turn_rows,
      ``Fourier.Young.Grid.Column.run_eq, ``Fourier.Young.Grid.Column.cancel,
      ``Fourier.Young.Grid.Column.batch_iff, ``Fourier.Young.Cut.cancel,
      ``Fourier.Young.Cut.two_hits, ``Fourier.Young.Cut.pending_phase,
      ``Fourier.Strip.Interval.norm_sq, ``Fourier.Strip.Interval.signed_suffix,
      ``Fourier.Young.Cut.batched_of_slices, ``Fourier.Triangular.local_sum,
      ``Fourier.StarShuffle.source_shuffle, ``Fourier.Exterior.implementation_error,
      ``Fourier.Boundary.Nodes.interlaced, ``Fourier.DiagramWindow.unitary,
      ``Fourier.SignedWindow.Data.Interlaced.stream_isometric,
      ``Fourier.SignedWindow.Data.Interlaced.horizontal,
      ``Fourier.SignedWindow.Data.Interlaced.vertical,
      ``Fourier.SignedWindow.Data.Interlaced.clean_error,
      ``Fourier.FiniteExterior.Plan.resources, ``Fourier.ExteriorAngles.coherent,
      ``Fourier.Moments.residue, ``Fourier.PanelScale.corners,
      ``Fourier.ExteriorRates.grid_bill, ``Fourier.ExteriorSteps.frame_fields,
      ``Fourier.CausalSweep.columns, ``Fourier.SignedWindow.Data.Weak.columns,
      ``Fourier.SignedWindow.Data.bad_step_unitary_zero, ``Fourier.SignedWindow.Data.stream_columns,
      ``Fourier.SignedWindow.Data.stream_rows, ``Fourier.SignedWindow.Data.stream_entry,
      ``Fourier.SignedWindow.Data.horizontal_stream, ``Fourier.SignedWindow.Data.horizontal_inverse,
      ``Fourier.SignedWindow.Data.Physical.vertical_output, ``Fourier.SignedWindow.Data.Physical.vertical_columns,
      ``Fourier.Boundary.Nodes.Window.admissible_iff_horizontal, ``Fourier.Boundary.Nodes.Window.four_strips,
      ``Fourier.Boundary.Nodes.Window.crossing_eq_pieri, ``Fourier.Boundary.Nodes.Window.pieri_minor,
      ``Fourier.Boundary.Nodes.Window.vertical_product, ``Fourier.Boundary.Nodes.Window.selected_cutCounts,
      ``Fourier.Boundary.Nodes.Window.selected_detour_phase, ``Fourier.Boundary.Nodes.Window.vertical_entry,
      ``Fourier.Boundary.Nodes.Window.vertical_minor, ``Fourier.Strip.Interval.star_overlap,
      ``Fourier.Young.PieriMove.interval_identity, ``Fourier.Young.PieriMove.active_entry,
      ``Fourier.Young.PieriMove.normalized_star, ``Fourier.Young.PieriMove.normalized_active,
      ``Fourier.Young.PieriDetour.normalized_detour, ``Fourier.Young.PieriDetour.normalized_overlap,
      ``Fourier.RectangleSchedule.round_trip, ``Fourier.RectangleSchedule.reverse_round_trip,
      ``Fourier.RectangleSchedule.Tile.inverse_agreement, ``Fourier.RectangleSchedule.rectangleEquiv,
      ``Fourier.RectangleSchedule.signed_rectangle, ``Fourier.RectangleSchedule.signed_rectangle_inverse,
      ``Fourier.Young.StripTelescoping.row, ``Fourier.Young.StripTelescoping.col,
      ``Fourier.Boundary.Nodes.Window.padded_row_sq, ``Fourier.Boundary.Nodes.Window.padded_col_sq,
      ``Fourier.Young.PieriWeights.padded_old, ``Fourier.Young.PieriWeights.padded_star,
      ``Fourier.Young.StripSeed.vector_norm, ``Fourier.Young.StripSeed.lifted_apply,
      ``Fourier.Young.StripSeed.star, ``Fourier.Young.StripSeed.active, ``Fourier.Young.StripSeed.detour,
      ``Fourier.Young.VerticalCoefficient.active_cut, ``Fourier.Young.PieriEvent.element_eq,
      ``Fourier.Boundary.Nodes.Window.event_coeff, ``Fourier.Boundary.Nodes.Window.event_vertical,
      ``Fourier.Boundary.Nodes.Window.young_minor, ``Fourier.Boundary.Nodes.Window.young_vertical_minor,
      ``Fourier.DiagramWindow.incoming, ``Fourier.DiagramWindow.outgoing, ``Fourier.DiagramWindow.signedSplit,
      ``Fourier.DiagramWindow.signed_initial, ``Fourier.DiagramWindow.signed_final,
      ``Fourier.FrameOrder.action_order, ``Fourier.FrameOrder.gather_order,
      ``Fourier.FrameOrder.grid_order, ``Fourier.FrameOrder.panel_order,
      ``Fourier.FrameOrder.grid_adjoint, ``Fourier.FrameOrder.panel_adjoint,
      ``Fourier.Billed.reverse, ``Fourier.run_reverse,
      ``Fourier.Young.StripSeed.zero_of_invalid, ``Fourier.Young.StripSeed.vector_projection,
      ``Fourier.Young.SignedInduction.old_recurrence, ``Fourier.Young.SignedInduction.star_recurrence,
      ``Fourier.Young.SignedInduction.old_zero, ``Fourier.Young.SignedInduction.star_zero,
      ``Fourier.DiagramWindow.OutputStrip.orders, ``Fourier.DiagramWindow.OutputStrip.chain,
      ``Fourier.DiagramWindow.OutputStrip.horizontal_coefficient, ``Fourier.DiagramWindow.OutputStrip.vertical_coefficient,
      ``Fourier.Young.SignedInduction.Stream.global, ``Fourier.Young.SignedInduction.Stream.cuts_valid,
      ``Fourier.DiagramWindow.InputStrip.orders, ``Fourier.DiagramWindow.InputStrip.coefficient,
      ``Fourier.RectangleSchedule.Geometry.rectangle_inverse, ``Fourier.RectangleSchedule.Geometry.rectangle_unitary,
      ``Fourier.RectangleSchedule.Geometry.chainsEquiv, ``Fourier.RectangleSchedule.Geometry.closed_unitary,
      ``Fourier.Young.Cut.suffix_kernel, ``Fourier.Young.Cut.orbit_valid,
      ``Fourier.Young.Cut.orbit_invalid, ``Fourier.Young.Cut.assignment_norm,
      ``Fourier.Young.Cut.signed_suffix, ``Fourier.Young.Cut.sweep_sum,
      ``Fourier.DiagramWindow.PhysicalStream.single_column, ``Fourier.DiagramWindow.PhysicalStream.cell,
      ``Fourier.DiagramWindow.PhysicalStream.recover, ``Fourier.DiagramWindow.PhysicalStream.transfer_zero,
      ``Fourier.DiagramWindow.InputStrip.Placement.collect_signed, ``Fourier.DiagramWindow.RawPrefix.chronology,
      ``Fourier.Young.Cut.existsUnique_base_iff, ``Fourier.Young.SignedInduction.Stream.maskPermutation_unique,
      ``Fourier.Young.SignedInduction.Stream.perm_append_mul, ``Fourier.DiagramWindow.OpenCell.full_cell,
      ``Fourier.DiagramWindow.OpenCell.sweep_full, ``Fourier.DiagramWindow.RowPath.sweep,
      ``Fourier.RectangleSchedule.Geometry.coeff_norm, ``Fourier.RectangleSchedule.Geometry.full_ordered,
      ``Fourier.RectangleSchedule.Geometry.closed_ordered, ``Fourier.RectangleSchedule.Geometry.ordered_isometry,
      ``Fourier.DiagramWindow.Ribbon.exchange_embed, ``Fourier.DiagramWindow.Ribbon.exchange_sign,
      ``Fourier.DiagramWindow.Ribbon.overlap, ``Fourier.DiagramWindow.Ribbon.expansion,
      ``Fourier.DiagramWindow.Ribbon.columns, ``Fourier.DiagramWindow.Ribbon.rows,
      ``Fourier.CliffordT.realizes_steps, ``Fourier.CliffordT.Realizes.guarantee,
      ``Fourier.CliffordT.eval_place, ``Fourier.CliffordT.column_outside,
      ``Fourier.CliffordT.eval_toffoli, ``Fourier.CliffordT.Reversible.eval_lower,
      ``Fourier.CliffordT.Boolean.Job.circuit_basis, ``Fourier.CliffordT.Boolean.Job.circuit_gates,
      ``Fourier.CliffordT.Boolean.Compare.strict, ``Fourier.CliffordT.Boolean.Compare.nonstrict,
      ``Fourier.CliffordT.Boolean.Compare.gates, ``Fourier.CliffordT.Boolean.Compare.wires,
      ``Fourier.SignedWindow.Data.block_sign, ``Fourier.SignedWindow.Data.block_magnitude,
      ``Fourier.DiagramWindow.Ribbon.inLabels, ``Fourier.DiagramWindow.Ribbon.outLabels,
      ``Fourier.DiagramWindow.Ribbon.cancel_scaling, ``Fourier.Cauchy.Square.Strict.exterior,
      ``Fourier.Young.Cut.suffix_splice, ``Fourier.Young.Cut.first_parseval,
      ``Fourier.DiagramWindow.RowPath.normalized, ``Fourier.RectangleSchedule.Geometry.column_entry,
      ``Fourier.RectangleSchedule.Geometry.rectangle_columns, ``Fourier.RectangleSchedule.Geometry.ColumnStart.output_support,
      ``Fourier.RectangleSchedule.Geometry.ColumnStart.expansion, ``Fourier.RectangleSchedule.Geometry.ColumnStart.pair_sweep,
      ``Fourier.RectangleSchedule.Geometry.encode_step, ``Fourier.RectangleSchedule.Geometry.sweep_rectangle,
      ``Fourier.Young.Cut.sweep_deletions, ``Fourier.RectangleSchedule.Geometry.fourier_rectangle,
      ``Fourier.DiagramWindow.Ribbon.factorization, ``Fourier.DiagramWindow.Ribbon.exchange_vector,
      ``Fourier.DiagramWindow.Ribbon.counted_formula, ``Fourier.DiagramWindow.Ribbon.reverse_vector,
      ``Fourier.DiagramWindow.Ribbon.dimension, ``Fourier.CliffordT.Rotation.guarantee,
      ``Fourier.CliffordT.Rotation.dyadic, ``Fourier.CliffordT.Rotation.slots,
      ``Fourier.RectangleSchedule.Geometry.encoded_parseval, ``Fourier.RectangleSchedule.Geometry.closed_entry,
      ``Fourier.RectangleSchedule.Geometry.closed_project, ``Fourier.RectangleSchedule.Geometry.closed_read_fourier,
      ``Fourier.RectangleSchedule.Geometry.closed_read_inverse, ``Fourier.RectangleSchedule.Geometry.closed_synthesis,
      ``Fourier.Young.Cut.same_slots, ``Fourier.Young.Cut.assignment_reconstruct,
      ``Fourier.Young.Cut.load_prepare, ``Fourier.Young.Cut.load_eval,
      ``Fourier.RectangleSchedule.Geometry.ColumnStart.load, ``Fourier.RectangleSchedule.Geometry.ColumnStart.open_expr,
      ``Fourier.DiagramWindow.Ribbon.Sweep.before_sweep, ``Fourier.DiagramWindow.Ribbon.Sweep.after_sweep,
      ``Fourier.DiagramWindow.Ribbon.Sweep.capacity, ``Fourier.CliffordT.Synthesis.Levels.price,
      ``Fourier.CliffordT.Synthesis.Routine.certified, ``Fourier.CliffordT.Synthesis.Target.near_bit,
      ``Fourier.RectangleSchedule.Geometry.ColumnStart.open_pair_sweep, ``Fourier.RectangleSchedule.Geometry.open_rectangle,
      ``Fourier.RectangleSchedule.Geometry.open_suffix, ``Fourier.RectangleSchedule.UnitGrid.transform_eq,
      ``Fourier.RectangleSchedule.UnitGrid.ordered_fourier, ``Fourier.RectangleSchedule.UnitGrid.matrix_element,
      ``Fourier.Young.Cut.Panel.Colors.transport, ``Fourier.Young.Cut.Panel.Colors.route_hits,
      ``Fourier.Young.Cut.Panel.Colors.run_support, ``Fourier.Young.Cut.Panel.Colors.routing,
      ``Fourier.CliffordT.Synthesis.Routine.standalone, ``Fourier.CliffordT.Synthesis.Increment.exterior,
      ``Fourier.CliffordT.Boolean.Arithmetic.oracle_basis, ``Fourier.CliffordT.Boolean.Arithmetic.Product.basis,
      ``Fourier.CliffordT.Boolean.Arithmetic.Product.gates,
      ``Fourier.RectangleSchedule.Geometry.openEncoded_inner, ``Fourier.RectangleSchedule.Geometry.end_orthonormal,
      ``Fourier.RectangleSchedule.Geometry.sweep_ends, ``Fourier.RectangleSchedule.Geometry.reverse_ends,
      ``Fourier.RectangleSchedule.Geometry.enter_inner, ``Fourier.RectangleSchedule.Geometry.act_ends,
      ``Fourier.RectangleSchedule.UnitGrid.encoded_coordinates, ``Fourier.RectangleSchedule.UnitGrid.action_intertwine,
      ``Fourier.RectangleSchedule.UnitGrid.marked_mask, ``Fourier.RectangleSchedule.UnitGrid.action_cancel,
      ``Fourier.Young.Cut.Panel.Colors.read_parseval, ``Fourier.Young.Cut.Panel.Colors.table_action,
      ``Fourier.CliffordT.Boolean.Arithmetic.Division.gates, ``Fourier.CliffordT.Boolean.Arithmetic.Division.basis,
      ``Fourier.CliffordT.Boolean.Arithmetic.Division.correct,
      ``Fourier.Contents.Reading.run_character, ``Fourier.Contents.Reading.refilled_character,
      ``Fourier.Contents.Reading.slab_change, ``Fourier.Contents.Reading.half_item,
      ``Fourier.Contents.Reading.marks_all, ``Fourier.Contents.Reading.public_sum,
      ``Fourier.Contents.Reading.volume_le, ``Fourier.Contents.Reading.carrier_index,
      ``Fourier.Young.Cut.Panel.Series.restored, ``Fourier.Young.Cut.Panel.Colors.central_inner,
      ``Fourier.Young.Cut.Panel.Colors.central_inverse, ``Fourier.RectangleSchedule.Geometry.Seam.whole_lists,
      ``Fourier.RectangleSchedule.Geometry.Seam.from_open, ``Fourier.RectangleSchedule.UnitGrid.physical_rank,
      ``Fourier.RectangleSchedule.UnitGrid.BandKernel.commute_segment,
      ``Fourier.CliffordT.Boolean.Arithmetic.Root.basis, ``Fourier.CliffordT.Boolean.Arithmetic.Root.gates,
      ``Fourier.CliffordT.Boolean.Arithmetic.Signed.update_correct, ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.safe,
      ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.answer, ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.basis,
      ``Fourier.Contents.Reading.tiling, ``Fourier.Contents.Reading.assemble_injective, ``Fourier.Contents.Reading.at_filling,
      ``Fourier.Carrier.Circuit.extracted, ``Fourier.Carrier.Circuit.on_image, ``Fourier.Carrier.Circuit.clean,
      ``Fourier.Carrier.Circuit.save_basis, ``Fourier.Carrier.Circuit.save_restore, ``Fourier.Carrier.Circuit.restrict_band,
      ``Fourier.Contents.Reading.turn_slab, ``Fourier.Contents.Reading.slab_character,
      ``Fourier.RectangleSchedule.Geometry.Seam.sandwich, ``Fourier.Young.Cut.Panel.Series.destination,
      ``Fourier.RectangleSchedule.UnitGrid.RowBand.kernel_action, ``Fourier.RectangleSchedule.UnitGrid.RowBand.lower,
      ``Fourier.RectangleSchedule.UnitGrid.RowBand.upper, ``Fourier.RectangleSchedule.UnitGrid.BandKernel.Transport.along_eq,
      ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.prob_correct, ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.prob_size,
      ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.prob_basis, ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.prob_gates,
      ``Fourier.Carrier.Circuit.orbit_copy, ``Fourier.Carrier.Circuit.expand, ``Fourier.Carrier.Circuit.decoupled, ``Fourier.Carrier.Circuit.undo,
      ``Fourier.Carrier.Circuit.Across.shift_eq, ``Fourier.Carrier.Circuit.Across.save_restore, ``Fourier.Carrier.Circuit.saved_at,
      ``Fourier.Contents.Reading.send_character, ``Fourier.Contents.Reading.write_signed, ``Fourier.Contents.Reading.write_read,
      ``Fourier.RectangleSchedule.UnitGrid.Junction.intertwine, ``Fourier.RectangleSchedule.UnitGrid.Slots.carrier_law,
      ``Fourier.RectangleSchedule.UnitGrid.Slots.row_lower, ``Fourier.RectangleSchedule.UnitGrid.Slots.natural_segment,
      ``Fourier.Young.Cut.Panel.Series.moved_span, ``Fourier.RectangleSchedule.Geometry.Seam.compressed_expansion,
      ``Fourier.RectangleSchedule.Geometry.Seam.circuit, ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.angle_error,
      ``Fourier.Contents.Reading.both_signed, ``Fourier.Contents.Reading.both_clean,
      ``Fourier.Contents.Reading.Bank.clean, ``Fourier.Contents.Reading.Bank.store_prepared,
      ``Fourier.Contents.Reading.Bank.Meeting.ready, ``Fourier.Contents.Reading.Bank.Meeting.crossing,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.independent, ``Fourier.RectangleSchedule.UnitGrid.Chunks.natural,
      ``Fourier.RectangleSchedule.UnitGrid.Slots.column_done, ``Fourier.RectangleSchedule.UnitGrid.Slots.column_waiting,
      ``Fourier.Young.Cut.Panel.Gauge.twist_plan, ``Fourier.Young.Cut.Panel.Gauge.phase_split,
      ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.coefficient_accurate, ``Fourier.CliffordT.Boolean.Arithmetic.Cordic.tape_accuracy,
      ``Fourier.CliffordT.Probability.complete, ``Fourier.CliffordT.Probability.slot_bound,
      ``Fourier.RectangleSchedule.UnitGrid.Slots.local_carrier, ``Fourier.RectangleSchedule.UnitGrid.Slots.line_carrier,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.slab_inside, ``Fourier.RectangleSchedule.UnitGrid.Chunks.complete,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.rearranged, ``Fourier.RectangleSchedule.UnitGrid.Chunks.fixed_order,
      ``Fourier.RectangleSchedule.UnitGrid.Arbitrary.independent, ``Fourier.RectangleSchedule.UnitGrid.anyCut_route,
      ``Fourier.RectangleSchedule.UnitGrid.Slots.any_natural_transfer, ``Fourier.RectangleSchedule.UnitGrid.transfer_comp,
      ``Fourier.RectangleSchedule.Geometry.Seam.vertical_circuit, ``Fourier.RectangleSchedule.Geometry.Seam.vertical_matrix,
      ``Fourier.Young.Cut.Panel.Gauge.coverage, ``Fourier.Factorial.digits_bijective, ``Fourier.Factorial.bank_product,
      ``Fourier.CliffordT.Digit.Request.exact_uniform, ``Fourier.CliffordT.Digit.Request.certified,
      ``Fourier.Young.Cut.Panel.signed_span,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.Window.signed, ``Fourier.RectangleSchedule.UnitGrid.Chunks.cross_branch,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.run_clean, ``Fourier.RectangleSchedule.UnitGrid.Chunks.grid_fourier,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.reference_fourier, ``Fourier.RectangleSchedule.UnitGrid.Slots.chunk_row_lower,
      ``Fourier.Benes.route, ``Fourier.Benes.gather_step,
      ``Fourier.CliffordT.Digit.Standard.column, ``Fourier.CliffordT.Digit.Standard.gate_bound, ``Fourier.CliffordT.Digit.Standard.wire_bound,
      ``Fourier.CliffordT.Digit.Bank.coherent, ``Fourier.CliffordT.Digit.Bank.prepare_slots,
      ``Fourier.RectangleSchedule.Geometry.EndSpace.packed, ``Fourier.RectangleSchedule.Geometry.EndSpace.complete,
      ``Fourier.RectangleSchedule.Geometry.EndSpace.entry_orthonormal, ``Fourier.RectangleSchedule.Geometry.EndSpace.lossless,
      ``Fourier.RectangleSchedule.Geometry.EndSpace.forward_signed, ``Fourier.RectangleSchedule.Geometry.EndSpace.clean_signed,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.bank_order,
      ``Fourier.RectangleSchedule.UnitGrid.anyCut_turn, ``Fourier.RectangleSchedule.UnitGrid.Slots.chunk_column,
      ``Fourier.Benes.action_exact, ``Fourier.Benes.action_public, ``Fourier.Benes.action_scheduled, ``Fourier.Benes.action_primitives,
      ``Fourier.Benes.controlled_cleanup, ``Fourier.Benes.stable_perm,
      ``Fourier.RectangleSchedule.Geometry.Seam.routed_circuit, ``Fourier.RectangleSchedule.Geometry.Seam.routed_vertical,
      ``Fourier.Fmm.Tag.unique, ``Fourier.Fmm.Tag.rectangle, ``Fourier.Fmm.Cloud.relative, ``Fourier.Fmm.Geometry.rectangle_bound,
      ``Fourier.Fmm.Geometry.acceptance_slack, ``Fourier.Fmm.Geometry.hit_overlap,
      ``Fourier.RectangleSchedule.UnitGrid.Slice.restrict,
      ``Fourier.RectangleSchedule.UnitGrid.Slice.Place.translated, ``Fourier.RectangleSchedule.UnitGrid.Slice.Place.put_injective,
      ``Fourier.RectangleSchedule.UnitGrid.Slice.Place.face_matrix, ``Fourier.RectangleSchedule.UnitGrid.Slice.Place.path_restrict,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.Window.restricted, ``Fourier.RectangleSchedule.UnitGrid.Chunks.Window.all_outputs,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.Window.physical_signed, ``Fourier.RectangleSchedule.UnitGrid.Chunks.Window.entry,
      ``Fourier.Secondary.sweep, ``Fourier.Secondary.move_bound, ``Fourier.Secondary.calls_exact, ``Fourier.Secondary.layout_exact, ``Fourier.Secondary.mixed_actual,
      ``Fourier.RectangleSchedule.Geometry.Seam.grouped_circuit, ``Fourier.RectangleSchedule.Geometry.Seam.grouped_vertical,
      ``Fourier.Fmm.Geometry.L_iso, ``Fourier.Fmm.Geometry.R_iso, ``Fourier.Fmm.Geometry.cross, ``Fourier.Fmm.Geometry.amplified,
      ``Fourier.CliffordT.Source.reflect_correct, ``Fourier.CliffordT.Source.particle_run, ``Fourier.CliffordT.Source.particle_error,
      ``Fourier.Fmm.Geometry.circuit_plan,
      ``Fourier.RectangleSchedule.UnitGrid.Slice.word_rows, ``Fourier.RectangleSchedule.UnitGrid.Slice.word_cols,
      ``Fourier.RectangleSchedule.UnitGrid.Slice.delta, ``Fourier.RectangleSchedule.UnitGrid.Slice.pinned,
      ``Fourier.RectangleSchedule.UnitGrid.Slice.covered, ``Fourier.RectangleSchedule.UnitGrid.Slice.run_eq,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.Window.LineFiber.eigen,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.Window.intersections_le,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.Window.output_supported,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.Window.process_eq,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.grouped_correct, ``Fourier.RectangleSchedule.UnitGrid.Chunks.grouped_fourier,
      ``Fourier.Secondary.Chunks.label_clean, ``Fourier.Secondary.timeline_exact, ``Fourier.Secondary.secondary_calls, ``Fourier.Secondary.signed_call,
      ``Fourier.Young.Cut.Panel.Colors.memory_clean, ``Fourier.RectangleSchedule.Geometry.Seam.closed_circuit,
      ``Fourier.RectangleSchedule.Geometry.Seam.closed_vertical,
      ``Fourier.Fmm.Strict.flag_angle, ``Fourier.Fmm.Port.View.compiled, ``Fourier.Fmm.Port.View.launch,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.fixed_panels, ``Fourier.RectangleSchedule.UnitGrid.Chunks.volume_bound,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.motion,
      ``Fourier.SignedWindow.Data.Placement.matrix, ``Fourier.SignedWindow.Data.Placement.blocks,
      ``Fourier.Fmm.Tree.Lookup.Valid.compiled, ``Fourier.Fmm.Tree.Lookup.occupied, ``Fourier.Fmm.Tree.Lookup.absent,
      ``Fourier.Fmm.Strict.row_packet, ``Fourier.Fmm.Strict.col_packet,
      ``Fourier.Primary.clean, ``Fourier.Primary.ideal_clean, ``Fourier.Primary.calls_exact, ``Fourier.Primary.public_order,
      ``Fourier.DiagramWindow.free_modes, ``Fourier.DiagramWindow.grid_encoding, ``Fourier.DiagramWindow.grid_blocks,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.volume_slots, ``Fourier.RectangleSchedule.UnitGrid.Chunks.visit_bill,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.visit_steps,
      ``Fourier.Primary.word_budget, ``Fourier.Primary.mixed_count, ``Fourier.Primary.dispatch_clean, ``Fourier.Primary.realized,
      ``Fourier.RectangleSchedule.Geometry.Inbound.factor, ``Fourier.RectangleSchedule.Geometry.Inbound.entry_expansion,
      ``Fourier.Fmm.Integer.row_relative, ``Fourier.Fmm.Integer.col_relative, ``Fourier.Fmm.Integer.row_final, ``Fourier.Fmm.Integer.col_final,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.batchedGrid_eq, ``Fourier.RectangleSchedule.UnitGrid.Chunks.batchedGrid_inverse,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.bundle, ``Fourier.RectangleSchedule.UnitGrid.Chunks.Round.uniform,
      ``Fourier.RectangleSchedule.UnitGrid.Chunks.every_round, ``Fourier.RectangleSchedule.UnitGrid.Chunks.synchronized,
      ``Fourier.Young.Cut.half_isometry, ``Fourier.RectangleSchedule.Geometry.Inbound.core_cancel,
      ``Fourier.RectangleSchedule.Geometry.Inbound.core_synthesis,
      ``Fourier.Primary.virtual_correct, ``Fourier.Primary.panel_clean, ``Fourier.Primary.applyPanel_exact,
      ``Fourier.TraceChannel.batched_diamond, ``Fourier.TraceChannel.reduced_clean,
      ``Fourier.Guarantee.discard, ``Fourier.Amplification.two_promise_oaa,
      ``Fourier.Carrier.change_transport_restore, ``Fourier.Young.qft_apply] do
    unless roots.contains name do
      throwError "Missing declaration in audit: {name}"
  let collect : CollectAxioms.M Unit := roots.forM CollectAxioms.collect
  let (_, state) := (collect.run env).run {}
  for name in state.axioms do
    unless #[`propext, `Classical.choice, `Quot.sound].contains name do
      throwError "Unexpected axiom dependency: {name}"
  logInfo m!"Checked {count} Fourier modules. Axiom dependencies: {state.axioms}"

-- Precision example from §6 and edge cases for empty and singleton groups.
example : Fourier.frameBits 1000 20 = 54 := by decide
example : Fourier.slotBits 1000 20 1000 = 64 := by decide
example : Fourier.slotBits 1 1 0 = 23 := by decide
example : Fourier.slotBits 1 1 1 = 23 := by decide

-- Exactly 20 bits are necessary and sufficient for this real target.
example : Fourier.bits (1 / 1000000) = 20 := by
  have h := Fourier.bits_le_iff (show (0:ℝ) < 1 / 1000000 by norm_num)
  have upper := (h 20).mpr (by norm_num [Fourier.tol])
  have lower : ¬ Fourier.bits (1 / 1000000) ≤ 19 := by
    rw [h 19]
    norm_num [Fourier.tol]
  omega

-- First non-base width and two boundary bisections.
set_option exponentiation.threshold 8192 in
set_option maxRecDepth 16384 in
example : Fourier.Layout.t (2^4096 + 1) = 4099 ∧
    Fourier.Layout.w (2^4096 + 1) = 2^3936 := by decide +kernel

open Fourier in
example : Children ⟨.action, 4⟩ [⟨.action, 1⟩, ⟨.action, 3⟩, ⟨.gather, 4⟩, ⟨.gather, 4⟩] :=
  .permutation rfl (by decide) (by decide)

open Fourier in
example : Children ⟨.gather, 7⟩ [⟨.gather, 4⟩, ⟨.gather, 3⟩, ⟨.panel, 7⟩] :=
  .evenOdd rfl (by decide) (by decide) (by decide)
