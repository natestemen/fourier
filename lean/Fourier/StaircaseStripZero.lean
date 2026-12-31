import Fourier.StaircaseStripDevice

/-!
# An empty dictionary returns the blank coordinate

The angle chart agrees with the physical lookup even when there are
no rows to sample. The entire sampler is still executed and charged.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel
open CliffordT CliffordT.Digit CliffordT.Synthesis CliffordT.Rotation FiniteExterior Fmm

namespace Column
variable {b d k : ℕ} {a : Plan} {I : Type} [Fintype I]
    {q : Fmm.Tree.Lookup a (b+d) d k}

theorem still (C : q.Calibration) (T : Fmm.Tree (b+d) d I) (p : Bits b)
    (ports : T.wire = line b d) (mass : ∀ x, Packet.mass (T.weight x) = 0)
    (correct : ∀ x, headWord x = p → ∀ i, C.angle i x = T.theta i x)
    (K : Routine) :
    C.reference (line b d) (ket _ (Fin.append p (fun _ => false)) false) =
      ket _ (Fin.append p (fun _ => false)) false := by
  apply sample_ext ((C.compiled (line b d) K).exactClean _ (ket_clean _ _ _)) (ket_clean _ _ _)
  intro x z
  rw [amplitude C T p ports correct,Tree.amplitude,Tree.root,mass,if_pos rfl,
    ket_sample,Tree.initial]
  simp only [ready_iff T ports,split,delta]
  by_cases h : tail x = fun _ => false
  · simp [h]
  · simp [h]

end Column

namespace Device
variable {a : Plan} {b r : ℕ} (site : Bits b → Option (Stock a r))
    (D : Stock a r) (p : Bits b)

theorem idle (K : Routine) (name : site p = some D) (empty : IsEmpty D.lines.Active) :
    target site (frame p (fun _ => false) D.start) = frame p (fun _ => false) D.start := by
  have named : site (Column.headWord (Fin.append p D.ready)) = some D :=
    (congrArg site ((Column.split _ _ _).mp rfl).1).trans name
  have loaded : Fin.append p D.ready ∘ Column.line b _ = D.ready :=
    ((Column.split _ _ _).mp rfl).2
  have inner : specification site (frame p (fun _ => false) D.ready) =
      frame p (fun _ => false) D.ready := by
    apply Column.still
      (Sample.chart (Column.line b (extent a)) (fun q => site (Column.headWord q)))
      (tree (D.lines.square a D.fits) (Column.line _ _)) (Fin.append p D.ready) rfl _ _ K
    · intro x
      simp [Packet.mass]
    · exact fun _ => Sample.exact _ (fun q => site (Column.headWord q)) D _ named loaded
  rw [target,LinearIsometryEquiv.trans_apply,LinearIsometryEquiv.trans_apply,
    load,inner,unload]

end Device
end Fourier.Staircase.Peel
