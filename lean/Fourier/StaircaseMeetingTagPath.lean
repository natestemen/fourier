import Fourier.StaircaseMeetingMatching

/-!
# Public references for the path portion of the tag

The same positions survive both ordinary visits to this band pair.
Only the cells of the row matching need a data-dependent test.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip Exchange.OpenRun.Padding.Active

variable {n b : ℕ} {s : Orientation} (W : Tile n)

def bound (j : ℕ) :=
  j ≤ W.pre.length ∨ W.pre.length+(W.rows.size+W.cols.size) ≤ j

theorem first_same (z : First W s) (j : ℕ) (ok : bound W j) :
    (W.before s z).shape j = (W.view z.1).shape j := by
  have e := reindex_shape s W.start_frame (congrArg (· ++ W.rest) W.shift_cells)
    (W.place.put (W.view z.1) W.placed (ready_initial _ _) z.2)
  exact (congrFun e j).trans (W.place.outer (W.view z.1) z.2
    (ready_initial _ _).shuffle.2.2 ok)

theorem last_same (z : Last W s) (j : ℕ) (ok : bound W j) :
    (W.after s z).shape j = (W.view z.1).shape j := by
  have e := reindex_shape s W.end_frame (rfl : W.rest = W.rest)
    (W.place.put (W.view z.1) W.placed (Slice.Place.end_ready _ _) z.2)
  exact (congrFun e j).trans (W.place.outer (W.view z.1) z.2 (Slice.Place.end_length _ _) ok)

variable {α : Type} (P : Position n) (c : α → W.Segment s)
    (u : α → (grid s).Cut P.path P.pending)

theorem path (same : ∀ z j, bound W j → (u z).shape j = (W.view (c z)).shape j) (b : ℕ) :
    Wires (fun z => P.encode (u z) b) (fun z => Binary.array b (2*b) (changes W (c z))) := by
  intro i
  obtain ⟨⟨j,t⟩,rfl⟩ := finProdFinEquiv.surjective i
  by_cases h : j.val < (frame W).path.length
  · by_cases o : outer W j.val
    · have e : j.val < P.path.length := by rw [P.length,← (frame W).length];exact h
      refine .inl ⟨Fin.natAdd _ (finProdFinEquiv (j,t)),fun z => ?_⟩
      have a : bound W j.val := by unfold bound;unfold outer at o;omega
      have b' : bound W (j.val+1) := by unfold bound;unfold outer at o;omega
      simp only [Position.encode,Fin.append_right,Binary.array,Binary.field_at,dif_pos e,dif_pos h,
        changes,if_pos o,Position.changes,Position.delta,same z _ a,same z _ b']
    · exact .inr ⟨Binary.pair b (0,0) t,fun z => by
        simp only [Binary.array,Binary.field_at,dif_pos h,changes,if_neg o]⟩
  · exact .inr ⟨Binary.pair b (0,0) t,fun z => by
      simp only [Binary.array,Binary.field_at,dif_neg h]⟩

theorem last_tag (b : ℕ) : Wires (outgoing W (s := s) b)
    (fun z => tag W z.1 b) := by
  apply Wires.append _ (path W (last W) Sigma.fst (fun z => W.after s z) (last_same W) b)
  intro i
  refine .inl ⟨i.castAdd _,fun z => ?_⟩
  change _ = (last W).encode (W.after s z) b _
  rw [Position.encode,Fin.append_left,last_match]

theorem first_path (b : ℕ) : Wires (incoming W (s := s) b)
    (fun z => Binary.array b (2*b) (changes W z.1)) :=
  path W (first W) Sigma.fst (fun z => W.before s z) (first_same W) b

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
