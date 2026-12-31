import Fourier.StaircaseSweepDriver
import Fourier.CutEncoding

/-!
# A full signed sweep conditional on shared instructions

Circuit lengths and precision losses are both charged to the actual
list of meetings, with one final permutation of pending addresses.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open Young Strip CliffordT Particle.Tagged

variable {n b N m p t Q : ℕ} {s d : Orientation} {f a : Frontier}
    {xs ds : List Cell} {R : Partition n}

/-- At every ordinary cut a row-indexed matching and a path of length
2n suffice. Both arrays have publicly allocated trailing zeros. -/
def TapeMap.concrete (s : Orientation) (small : n ≤ b)
    (room : Chunks.Position.cutBits b ≤ Q) : TapeMap n s Q where
  encode := fun {a cs} av =>
    let u : Chunks.Position n := ⟨a,cs,av⟩
    Function.Embedding.trans ⟨(fun x => u.encode x b),u.encode_inj small⟩ (Staircase.pad room)

def charge (N p t b : ℕ) (left right : Meeting → ℝ) (j : Meeting) :=
  left j + (j.cells:ℝ)*tol (allocation N p t b).r + right j

theorem Plan.physical (P : Plan R f ds a xs) (B : Shapes R) (d : Orientation)
    (E : TapeMap n s Q) (av : Reachable n a xs) (fv : Reachable n f ds)
    (fit : n ≤ b) (large : b ≤ 2*N) (ports : data (allocation N p t b) ≤ m)
    (room : externalBits N p t b ≤ Site.fullSize b m)
    (left right : Meeting → ℝ) (lp : ∀ j, 0 ≤ left j) (rp : ∀ j, 0 ≤ right j)
    (cost : Meeting → ℕ) (last : ℕ)
    (finish : ∀ {ks : List Cell} (reach : Reachable n f ks) (e : ks.Perm ds),
      ∃ U : Circuit Q, U.length ≤ last ∧ ∀ x : Space s f ks,
        eval U (E.atCut reach x) = E.atCut fv (wire s f e x))
    (step : ∀ {ks : List Cell} (W : Tile n) (order : ks.Perm (W.cells ++ W.rest))
      (x : R.has false W.rows) (y : R.has true W.cols),
      let A := pairShapes B W x y
      let j := W.meeting A d
      j ∈ P.ledger B d →
      ∃ U : E.Shared W order A d fit large ports room (left j) (right j),
        U.gates.length ≤ cost j) :
    ∃ U : Circuit Q, U.length ≤ (P.ledger B d |>.map cost).sum + last ∧
      ∀ v : GroupN n → ℂ, WordSigned B d v →
        dist (eval U (E.placed av v)) (E.placed fv v) ≤
          ((P.ledger B d).map (charge N p t b left right)).sum * amplitudeNorm v := by
  induction P with
  | done e =>
    obtain ⟨U,le,run⟩ := finish av e
    refine ⟨U,by simpa [ledger] using le,fun v _ => ?_⟩
    rw [TapeMap.placed,TapeMap.placed,run,relist av fv e v,dist_self]
    simp [ledger]
  | @next ks W x y _ order tail ih =>
    obtain ⟨U,costU⟩ := step W order x y (by rw [ledger];exact List.mem_cons_self)
    obtain ⟨V,costV,run⟩ := ih W.finish (by
      intro ks' J order' a b _ _ h
      exact step J order' a b (by rw [ledger];exact List.mem_cons_of_mem _ h))
    refine ⟨U.gates ++ V,?_,fun v ok => ?_⟩
    · rw [List.length_append,ledger,List.map_cons,List.sum_cons,Nat.add_assoc]
      exact Nat.add_le_add costU costV
    · rw [eval_append,ledger,List.map_cons,List.sum_cons,add_mul]
      refine (dist_triangle _ (eval V (E.placed W.finish v)) _).trans
        (add_le_add ?_ (run v ok))
      rw [(eval V).isometry.dist_eq]
      exact U.close (lp _) (rp _) av (lines_of_signed B W x y ok)

end Fourier.Staircase.Sweep
