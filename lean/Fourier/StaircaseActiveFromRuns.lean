import Fourier.StaircaseActiveRunSum

/-!
# The inverse conversion from the canonical list to short axes

Both histogram probes evaluate bounded suffix sums. This gives the
same short axes used by the physical vertices directly from a cached
run list, without a search for a column in each individual row.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Axes
open CliffordT DiagramWindow Budget Cauchy.Cuts FiniteExterior RectangleSchedule.UnitGrid.Chunks

variable {α : Type} {m k : ℕ} {X : Input α} {a : Plan}
    (H : Room X m) (D : α → YoungDiagram) (A : α → Runs.ListAt a)
    (fit : ∀ z, (D z).card ≤ m) (normal : ∀ z, Runs.Move.Normal (D z) (A z))
    (read : Reads X.data (fun z => Runs.code a (D z) (A z))) (width : X.width = a.d)
    (room : a.K-1 ≤ X.cap)

def runField (b : Bool) : X.Has (fun z i => Runs.number (A z i) b) :=
  ⟨X.wire _ (by
    intro j
    obtain ⟨⟨i,t⟩,rfl⟩ := finProdFinEquiv.surjective j
    obtain ⟨ref,action⟩ := read (Fin.natAdd a.d (Runs.fields a (i,b,t.cast width)))
    refine .inl ⟨ref,fun z => ?_⟩
    rw [action]
    simp only [Runs.code,Fin.append_right,Function.comp_apply,Equiv.symm_apply_apply,pack,Binary.field_at]
    exact same_bit (i := t) (j := t.cast width) rfl _),
    fun z i => H.below (by
      have eq := ((normal z).describes (a := a) rfl).small i
      cases b
      · exact eq.1.trans (fit z)
      · exact eq.2.trans (fit z)),room⟩

def runQuery {q : α → Fin k → ℕ} (Q : X.Has q) :
    X.Has (fun z i => (D z).rowLen (q z i)) :=
  let h := runField H D A fit normal read width room false
  let w := runField H D A fit normal read width room true
  h.scan w Q true _ (fun z _ => (((normal z).describes (a := a) rfl).rows _).symm)
    (fun z _ => H.below ((row_bound _ _).trans (fit z)))

def runSum (pre : Bool) :
    X.Has (fun z (i : Fin (ambient m)) => contribution (D z) (A z) pre i.val) :=
  let K := runField H D A fit normal read width room false
  let z := X.zeros K.short
  let off := X.fixed (fun _ => pre.toNat) K.short (fun _ => bool_lt X.big _)
  let key := K.scalar off z z z (.minus .left .right) (by decide)
    (fun t i => (A t i).height-pre.toNat) (fun _ _ => rfl)
    (fun t i => (Nat.sub_le _ _).trans_lt (K.fit t i))
  let V := runQuery H D A fit normal read width room key
  V.scan K H.indices true _ (fun _ _ => rfl)
    (fun t _ => H.below ((contribution_le (normal t) _ _).trans (fit t)))

def of_runs : Axes X m D :=
  let first := runSum H D A fit normal read width room true
  let last := runSum H D A fit normal read width room false
  let z := X.zeros H.short
  ⟨fit,runQuery H D A fit normal read width room H.indices,
    first.scalar last z z z (.minus .left .right) (by decide) _
      (fun t i => from_sums (normal t) i.val)
      (fun t _ => H.below ((col_bound _ _).trans (fit t)))⟩

theorem of_runs_price :
    (of_runs H D A fit normal read width room).rows.price = 4 ∧
    (of_runs H D A fit normal read width room).cols.price = 28 := ⟨rfl,rfl⟩

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Axes
